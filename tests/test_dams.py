import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform

from dams.scenes import AL_MASSIRA, PIXEL, read
from dams.water import Curve, basin, fill, honest_errors, largest, match, order, water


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
    return {'assets': assets, 'properties': {'s2:processing_baseline': baseline, 'earthsearch:boa_offset_applied': applied}}


@pytest.mark.parametrize('applied', [True, False])
def test_a_lake_of_known_size(tmp_path, applied):
    green, infrared, hidden = read(scene(tmp_path, 3000, applied=applied), AL_MASSIRA)
    assert not hidden.any()
    assert largest(water(green, infrared)).sum() * PIXEL ** 2 / 1e6 == pytest.approx(np.pi * 9, rel=.01)


def test_clouds_are_marked_as_hidden(tmp_path):
    _, _, hidden = read(scene(tmp_path, 3000, cloud=True), AL_MASSIRA)
    assert hidden.sum() * PIXEL ** 2 / 1e6 == pytest.approx(np.pi * 9, rel=.01)


@pytest.fixture
def bathtub():
    """Round lakes from small to large, all seen perfectly."""
    y, x = np.mgrid[:200, :200]
    far = np.hypot(x - 100, y - 100)
    masks = np.array([far < r for r in range(20, 91, 5)])
    none = np.zeros_like(masks)
    where = basin(masks)
    return far, where, order(masks, none, where)


def test_half_a_lake_is_enough(bathtub):
    far, where, rank = bathtub
    clouds = np.zeros((200, 200), bool)
    clouds[:, :100] = True
    size = fill(rank, (far < 60) & ~clouds, clouds, where)
    assert size == pytest.approx((far < 60).sum() * PIXEL ** 2 / 1e6, rel=.01)


def test_glare_in_the_middle_does_not_shrink_the_lake(bathtub):
    far, where, rank = bathtub
    seen = far < 60
    seen[95:115, 95:115] = False
    assert fill(rank, seen, np.zeros((200, 200), bool), where) == pytest.approx((far < 60).sum() * PIXEL ** 2 / 1e6, rel=.01)


def test_images_that_make_no_sense_are_refused(bathtub):
    far, where, rank = bathtub
    nothing, all_hidden = np.zeros((200, 200), bool), np.ones((200, 200), bool)
    assert fill(rank, nothing, all_hidden, where) is None
    noise = np.random.default_rng(0).random((200, 200)) < .5
    assert fill(rank, noise, nothing, where) is None


def test_a_lake_that_looks_empty_is_refused(bathtub):
    far, where, rank = bathtub
    dry = np.zeros((200, 200), bool)
    assert fill(rank, dry, dry, where) is None


def test_ponds_are_not_the_lake():
    mask = np.zeros((50, 50), bool)
    mask[5:25, 5:25] = mask[40:43, 40:43] = True
    assert largest(mask).sum() == 400


def test_one_bad_image_does_not_stretch_the_basin():
    good = np.zeros((30, 30), bool)
    good[5:15, 5:15] = True
    bad = np.ones((30, 30), bool)
    assert basin([good, good, bad]).sum() == 100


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
