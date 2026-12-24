import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform

from dams.places import BY_NAME, DAMS
from dams.scenes import PIXEL, read, shift, slim
from dams.water import Curve, Looks, basin, fill, honest_errors, largest, match, steady, survey, water

AL_MASSIRA = BY_NAME['Al Massira']


def scene(folder, radius, cloud=False, baseline='05.11', applied=True):
    """Fake image files: a round lake of known radius in metres, on dry land."""
    x, y = transform('EPSG:4326', 'EPSG:32629', [-7.48], [32.40])
    size, origin = 4000, (x[0] // 20 * 20 - 40000, y[0] // 20 * 20 + 40000)
    grid = (np.arange(size) + .5) * 20
    lake = (grid[None, :] + origin[0] - x[0]) ** 2 + (origin[1] - grid[:, None] - y[0]) ** 2 < radius ** 2
    extra = 0 if applied else 1000
    layers = {'green': np.where(lake, 900, 1100) + extra, 'swir16': np.where(lake, 100, 2800) + extra, 'scl': np.where(lake, 9 if cloud else 6, 5)}
    assets = {}
    for name, values in layers.items():
        path = folder / f'{name}-{radius}-{cloud}-{applied}.tif'
        with rasterio.open(path, 'w', driver='GTiff', width=size, height=size, count=1, dtype='uint16', crs='EPSG:32629', transform=from_origin(*origin, 20, 20)) as f:
            f.write(values.astype('uint16'), 1)
        assets[name] = {'href': str(path)}
    return slim({'id': 'fake', 'assets': assets, 'properties': {'datetime': '2026-05-01T11:00:00Z', 's2:processing_baseline': baseline, 'earthsearch:boa_offset_applied': applied}})


@pytest.mark.parametrize('applied', [True, False])
def test_a_lake_of_known_size(tmp_path, applied):
    green, infrared, hidden = read([scene(tmp_path, 3000, applied=applied)], AL_MASSIRA)
    assert not hidden.any()
    assert largest(water(green, infrared)).sum() * PIXEL ** 2 / 1e6 == pytest.approx(np.pi * 9, rel=.01)


def test_clouds_are_marked_as_hidden(tmp_path):
    _, _, hidden = read([scene(tmp_path, 3000, cloud=True)], AL_MASSIRA)
    assert hidden.sum() * PIXEL ** 2 / 1e6 == pytest.approx(np.pi * 9, rel=.01)


@pytest.fixture
def bathtub():
    """Round lakes from small to large, all seen perfectly."""
    y, x = np.mgrid[:200, :200]
    far = np.hypot(x - 100, y - 100)
    looks, clear = Looks(far.shape), np.zeros(far.shape, bool)
    sizes = np.repeat([*range(20, 91, 5), *range(90, 19, -5)], 4)
    days = [str(np.datetime64('2026-01-01') + np.timedelta64(5 * i, 'D')) for i in range(len(sizes))]
    for day, size in zip(days, sizes):
        looks.add(day, far < size, clear)
    where, rank, areas = survey(looks)
    for day, size in list(zip(days, sizes))[3:-3]:
        assert areas[day] == pytest.approx((far < size).sum() * PIXEL ** 2 / 1e6)
    return far, where, rank


def test_half_a_lake_is_enough(bathtub):
    far, where, rank = bathtub
    clouds = np.zeros((200, 200), bool)
    clouds[:, :100] = True
    size = fill(rank, (far < 60) & ~clouds, clouds, where)
    assert size == pytest.approx((far < 60).sum() * PIXEL ** 2 / 1e6, rel=.01)


def test_glare_inside_the_lake_does_not_shrink_it(bathtub):
    far, where, rank = bathtub
    seen = far < 60
    seen[95:115, 130:150] = False
    assert fill(rank, seen, np.zeros((200, 200), bool), where) == pytest.approx((far < 60).sum() * PIXEL ** 2 / 1e6, rel=.01)


def test_images_that_make_no_sense_are_refused(bathtub):
    far, where, rank = bathtub
    nothing, all_hidden = np.zeros((200, 200), bool), np.ones((200, 200), bool)
    assert fill(rank, nothing, all_hidden, where) is None
    noise = np.random.default_rng(0).random((200, 200)) < .5
    assert fill(rank, noise, nothing, where) is None


def test_a_lake_misread_as_empty_is_refused_but_a_real_drought_is_kept():
    days = np.datetime64('2026-01-01') + np.arange(0, 200, 5).astype('timedelta64[D]')
    misread = np.full(40, 60.0)
    misread[20:24] = 1
    assert (~steady(days, misread)).nonzero()[0].tolist() == [20, 21, 22, 23]
    assert steady(days, np.where(np.arange(40) < 20, 60.0, 5.0)).all()


def test_a_flood_seen_only_today_is_believed():
    days = np.datetime64('2026-01-01') + np.arange(0, 100, 5).astype('timedelta64[D]')
    areas = np.full(20, 20.0)
    areas[-1] = 60
    assert steady(days, areas).all()
    areas[-1] = 5
    assert not steady(days, areas)[-1]


def test_ponds_are_not_the_lake():
    mask = np.zeros((50, 50), bool)
    mask[5:25, 5:25] = mask[40:43, 40:43] = True
    assert largest(mask).sum() == 400


def test_one_bad_image_does_not_stretch_the_basin():
    good = np.zeros((30, 30), bool)
    good[5:15, 5:15] = True
    bad = np.ones((30, 30), bool)
    looks = Looks(good.shape)
    for day, wet in enumerate([good, good, bad]):
        looks.add(day, wet, np.zeros(good.shape, bool))
    assert basin(looks).sum() == 100


def test_curve_and_errors_on_a_known_valley():
    days = np.datetime64('2026-01-01') + np.arange(0, 200, 20).astype('timedelta64[D]')
    areas = np.linspace(10, 100, 10)
    pairs = match(days, areas, [(d + np.timedelta64(1, 'D'), 2 * a ** 1.5) for d, a in zip(days, areas)])
    assert len(pairs) == 10
    guess, true = honest_errors(pairs)
    assert np.allclose(guess, true)
    assert Curve().fit(areas, 2 * areas ** 1.5).b == pytest.approx(1.5)


def test_no_pair_when_the_image_is_too_old():
    assert match(np.array(['2026-01-01'], 'datetime64[D]'), np.array([5.0]), [(np.datetime64('2026-01-09'), 1)]) == []


def test_official_volumes_are_plausible():
    import pandas as pd
    table = pd.read_csv('data/official.csv', parse_dates=['date'])
    assert not table.duplicated(['date', 'dam']).any()
    assert table['volume_mm3'].between(50, 3600).all()
    assert (table.groupby('dam').size() >= 14).all() and table['dam'].nunique() == 10
    assert len(table.query('dam == @AL_MASSIRA.name')) == 20


def test_the_shift_is_read_from_the_image():
    land, lake = np.full(1000, 2800.0), np.full(50, 90.0)
    assert shift(np.concatenate([land, lake])) == 0
    assert shift(np.concatenate([land, lake]) + 1000) == 1000


def test_snow_and_shadows_are_not_the_lake():
    looks = Looks((60, 60))
    lake, shadow = np.zeros((60, 60), bool), np.zeros((60, 60), bool)
    lake[5:15, 5:15] = shadow[25:55, 25:55] = True
    for day in range(40):
        looks.add(day, lake | (shadow & (day < 4)), np.zeros((60, 60), bool))
    assert (basin(looks) == lake).all()


def test_area_between_two_images():
    days = np.array(['2026-01-01', '2026-01-11', '2026-02-20'], 'datetime64[D]')
    pairs = match(days, np.array([10.0, 20.0, 60.0]), [(np.datetime64('2026-01-06'), 1), (np.datetime64('2026-01-30'), 2)])
    assert [p[1] for p in pairs] == [15]
