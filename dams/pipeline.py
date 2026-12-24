"""The weekly job, as a graph of tables. Dagster runs them in order and checks the result.

    dagster dev -m dams.pipeline              # look at the graph in a browser
    dagster job execute -m dams.pipeline -j weekly
"""
import json
import os
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
from dagster import AssetCheckResult, AssetSelection, Definitions, MaterializeResult, RetryPolicy, ScheduleDefinition, asset, asset_check, define_asset_job

from .forecast import WEEKS, ahead, backtest, score
from .measure import measure, merge
from .page import page as build_page
from .places import DAMS
from .rain import rain as fetch_rain
from .scenes import search
from .volumes import reports, volumes as to_volumes, weekly

LAKE = Path(os.environ.get('LAKE', 'results'))  # any folder: on this machine, or a mounted cloud bucket
AGAIN = 20  # days measured again each week: images can be published late or corrected
TODAY = lambda: date.fromisoformat(os.environ['TODAY']) if 'TODAY' in os.environ else date.today()
network = RetryPolicy(max_retries=3, delay=60)


def read_areas():
    files = [LAKE / 'areas.csv'] if (LAKE / 'areas.csv').exists() else [LAKE / f'{dam.key}.csv' for dam in DAMS]
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


@asset(retry_policy=network)
def new_images():
    """What the satellites took since last week."""
    newest = read_areas().groupby('dam')['date'].max()
    found = []
    for dam in DAMS:
        start = date.fromisoformat(newest[dam.name]) - timedelta(days=AGAIN)
        found += [(dam.name, day, items) for day, items in search(dam, start, TODAY())]
    (LAKE / 'new_images.json').write_text(json.dumps(found))
    return MaterializeResult(metadata={'images': len(found)})


@asset(deps=[new_images])
def areas():
    """The size of each lake on each new image, measured in parallel, then added to the history."""
    from pyspark.sql import SparkSession
    spark = SparkSession.builder.appName('dams').config('spark.sql.shuffle.partitions', 8).config('spark.ui.enabled', False).getOrCreate()
    history = read_areas()
    scenes = json.loads((LAKE / 'new_images.json').read_text())
    if not scenes:
        history.to_csv(LAKE / 'areas.csv', index=False)
        return MaterializeResult(metadata={'measured': 0})
    fresh = measure(spark, scenes, LAKE).cache()
    problems = {row['problem']: row['count'] for row in fresh.groupBy('problem').count().collect() if row['problem']}
    merged = merge(spark, spark.createDataFrame(history), fresh).toPandas()
    merged.to_csv(LAKE / 'areas.csv', index=False)
    spark.stop()
    return MaterializeResult(metadata={'read': len(scenes), 'rows': len(merged), 'refused': problems})


@asset(deps=[areas])
def volumes():
    """Cubic metres, after dropping the areas that contradict the weeks around them."""
    table = to_volumes(read_areas(), reports(LAKE))
    table.to_csv(LAKE / 'volumes.csv', index=False)
    return MaterializeResult(metadata={'rows': len(table)})


@asset(retry_policy=network)
def rain():
    old = pd.read_csv(LAKE / 'rain.csv')
    start = str(date.fromisoformat(old['date'].max()) - timedelta(days=30))
    new = fetch_rain(DAMS, start, str(TODAY()))
    pd.concat([old, new]).drop_duplicates(['dam', 'date'], keep='last').sort_values(['dam', 'date']).to_csv(LAKE / 'rain.csv', index=False)


@asset(deps=[volumes, rain])
def forecasts():
    """Volumes in 4, 8 and 12 weeks, with the errors made on the years since 2020."""
    table, water = pd.read_csv(LAKE / 'volumes.csv'), pd.read_csv(LAKE / 'rain.csv')
    series, made, scores = weekly(table), [], {}
    for weeks in WEEKS:
        past = backtest(series, table, water, weeks)
        scores[weeks] = score(past)
        made.append(ahead(series, table, water, weeks, past))
    pd.concat(made).to_csv(LAKE / 'forecasts.csv', index=False)
    (LAKE / 'scores.json').write_text(json.dumps(scores, indent=1))
    return MaterializeResult(metadata={f'{w} weeks': round(s['model'], 1) for w, s in scores.items()})


@asset(deps=[forecasts])
def page():
    table = pd.read_csv(LAKE / 'volumes.csv')
    result = build_page(table, reports(LAKE), LAKE, pd.read_csv(LAKE / 'forecasts.csv'), json.loads((LAKE / 'scores.json').read_text()))
    (LAKE / 'page.json').write_text(json.dumps(result, separators=(',', ':')))


@asset_check(asset=volumes, blocking=True)
def every_lake_is_recent():
    """Clouds can hide a lake for weeks in winter, but not for two months."""
    age = {dam: (TODAY() - date.fromisoformat(last)).days for dam, last in pd.read_csv(LAKE / 'volumes.csv').groupby('dam')['date'].max().items()}
    return AssetCheckResult(passed=len(age) == len(DAMS) and max(age.values()) <= 60, metadata={'days since last image': age})


@asset_check(asset=volumes, blocking=True)
def no_history_is_lost():
    rows = len(pd.read_csv(LAKE / 'volumes.csv'))
    return AssetCheckResult(passed=rows > 6000, metadata={'rows': rows})


job = define_asset_job('weekly', AssetSelection.all())
defs = Definitions(assets=[new_images, areas, volumes, rain, forecasts, page], asset_checks=[every_lake_is_recent, no_history_is_lost], jobs=[job],
                   schedules=[ScheduleDefinition(job=job, cron_schedule='17 5 * * 1', execution_timezone='Africa/Casablanca')])
