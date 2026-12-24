"""Read new images in parallel with Spark, and turn them into lake areas.

Reading images is slow and every image is independent, so each Spark worker takes a few.
Ten lakes a week fit on one machine; the same code on a cluster would do every lake in Africa.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .places import BY_NAME
from .scenes import read
from .water import fill, water

SCHEMA = 'dam string, date string, area_km2 double, problem string'


def one(name, day, items, folder):
    dam = BY_NAME[name]
    rings = np.load(Path(folder) / f'{dam.key}.npz')['rings']
    try:
        green, infrared, hidden = read(items, dam)
    except Exception as problem:  # one broken file must not stop the week
        return name, day, None, f'unreadable: {type(problem).__name__}'
    area = fill(rings, water(green, infrared) & ~hidden, hidden, rings > 0)
    return name, day, area, None if area is not None else 'hidden or unclear'


def measure(spark, scenes, folder, partitions=16):
    """scenes: list of (dam, day, images). Returns a Spark table, one row per dam and day."""
    folder = str(Path(folder).resolve())

    def work(batches):
        for batch in batches:
            yield pd.DataFrame([one(r.dam, r.day, json.loads(r.items_json), folder) for r in batch.itertuples()],
                               columns=['dam', 'date', 'area_km2', 'problem'])

    table = spark.createDataFrame([(dam, day, json.dumps(items)) for dam, day, items in scenes], 'dam string, day string, items_json string')
    return table.repartition(min(partitions, max(1, len(scenes)))).mapInPandas(work, SCHEMA)


def merge(spark, old, new):
    """Add the new areas to the history. If a day was measured twice, the newest measure wins."""
    old.createOrReplaceTempView('old')
    new.createOrReplaceTempView('new')
    return spark.sql('''
        SELECT dam, date, area_km2 FROM (
            SELECT *, row_number() OVER (PARTITION BY dam, date ORDER BY fresh DESC) AS place
            FROM (SELECT dam, date, area_km2, 0 AS fresh FROM old
                  UNION ALL
                  SELECT dam, date, area_km2, 1 AS fresh FROM new WHERE area_km2 IS NOT NULL))
        WHERE place = 1
        ORDER BY dam, date''')
