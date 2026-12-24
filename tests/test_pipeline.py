import numpy as np
import pandas as pd
import pytest

from dams.forecast import FEATURES, backtest, frame, prepare, score
from dams.measure import measure, merge
from dams.page import picture
from dams.places import BY_NAME
from dams.scenes import PIXEL
from dams.volumes import weekly
from tests.test_dams import scene


@pytest.fixture(scope='module')
def spark():
    from pyspark.sql import SparkSession
    session = SparkSession.builder.master('local[2]').config('spark.ui.enabled', False).config('spark.sql.shuffle.partitions', 2).getOrCreate()
    yield session
    session.stop()


def test_spark_measures_a_lake_and_survives_a_broken_file(spark, tmp_path):
    from dams.scenes import read
    from dams.water import water
    dam = BY_NAME['Al Massira']
    full = scene(tmp_path, 3000)
    green, infrared, _ = read([full], dam)
    half = scene(tmp_path, 2000)
    small = water(*read([half], dam)[:2])
    np.savez(tmp_path / 'al_massira.npz', rings=(water(green, infrared) * 1 + small * 1).astype('uint16'))
    broken = {**full, 'green': str(tmp_path / 'missing.tif')}
    rows = {r['date']: r for r in measure(spark, [('Al Massira', 'a', [full]), ('Al Massira', 'b', [half]), ('Al Massira', 'c', [broken])], tmp_path).collect()}
    assert rows['a']['area_km2'] == pytest.approx(np.pi * 9, rel=.01)
    assert rows['b']['area_km2'] == pytest.approx(np.pi * 4, rel=.01)
    assert rows['c']['area_km2'] is None and rows['c']['problem'].startswith('unreadable')


def test_a_new_measure_replaces_the_old_one(spark):
    old = spark.createDataFrame([('A', '2026-01-01', 1.0), ('A', '2026-01-06', 2.0)], 'dam string, date string, area_km2 double')
    new = spark.createDataFrame([('A', '2026-01-06', 3.0, None), ('A', '2026-01-11', None, 'hidden')], 'dam string, date string, area_km2 double, problem string')
    assert [tuple(r) for r in merge(spark, old, new).collect()] == [('A', '2026-01-01', 1.0), ('A', '2026-01-06', 3.0)]


@pytest.fixture(scope='module')
def years():
    """Two lakes that fill in winter and empty in summer, seen every 5 days."""
    days = pd.date_range('2017-01-01', '2024-12-30', freq='5D')
    wave = 60 + 30 * np.sin(2 * np.pi * days.dayofyear / 365.25)
    volumes = pd.concat([pd.DataFrame({'dam': dam, 'date': days.astype(str), 'volume_mm3': wave * size}) for dam, size in (('A', 1), ('B', 5))])
    rain = pd.concat([pd.DataFrame({'dam': dam, 'date': pd.date_range('2016-01-01', '2024-12-30').astype(str), 'rain_mm': 1.0}) for dam in 'AB'])
    return weekly(volumes), volumes, rain


def test_the_forecast_never_sees_the_future(years):
    series, volumes, rain = years
    cut = pd.Timestamp('2023-03-06')
    changed_volumes = volumes.assign(volume_mm3=volumes['volume_mm3'].where(volumes['date'] <= str(cut), 1.0))
    changed_rain = rain.assign(rain_mm=rain['rain_mm'].where(rain['date'] <= str(cut), 500.0))
    before, after = (frame(series, v, r, 8) for v, r in ((volumes, rain), (changed_volumes, changed_rain)))
    before, after = before[before['date'] <= cut], after[after['date'] <= cut]
    columns = [c for c in FEATURES if c in before]
    pd.testing.assert_frame_equal(before[columns], after[columns])
    assert not prepare(before, before[before['date'] < '2020']).empty


def test_the_forecast_learns_a_simple_season(years):
    result = score(backtest(*years, weeks=8, first=2021))
    assert result['model'] < .5 * result['no_change']


def test_long_gaps_are_not_invented():
    volumes = pd.DataFrame({'dam': 'A', 'date': ['2020-01-06', '2020-01-20', '2020-09-07'], 'volume_mm3': [10.0, 30.0, 50.0]})
    series = weekly(volumes)['A']
    assert series['2020-01-13'] == 20
    assert series['2020-02-03':'2020-08-31'].isna().all()


def test_the_picture_keeps_the_size_of_the_lake():
    y, x = np.mgrid[:600, :600]
    far = np.hypot(x - 300, y - 300)
    small = picture(np.where(far < 250, 300 - far, 0).astype('uint16'))
    import base64
    levels = np.frombuffer(base64.b64decode(small['levels']), 'uint8')
    assert (levels > 0).sum() * small['metres'] ** 2 == pytest.approx((far < 250).sum() * PIXEL ** 2, rel=.03)
    assert ((levels > 0) & (levels <= 125)).sum() / (levels > 0).sum() == pytest.approx(.5, abs=.03)
