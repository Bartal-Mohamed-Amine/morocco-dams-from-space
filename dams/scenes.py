"""Find satellite images and read the few pixels that matter.

Sentinel-2 images sit in a public archive as cloud-optimised files, so a program
can read a small window of an 800 MB scene without downloading the rest.
"""
from dataclasses import dataclass

import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

SEARCH = 'https://earth-search.aws.element84.com/v1/search'
PIXEL = 20  # metres
CLOUDY = (0, 1, 3, 8, 9, 10)  # no data, defective, shadow, cloud, cirrus


@dataclass(frozen=True)
class Dam:
    name: str
    box: tuple          # west, south, east, north
    tile: str           # Sentinel-2 grid square that holds the whole lake
    capacity: float     # millions of cubic metres


AL_MASSIRA = Dam('Al Massira', (-7.66, 32.28, -7.30, 32.52), 'MGRS-29SPR', 2649.54)


def search(dam, start, end, max_cloud=70):
    """Images of the dam between two dates, oldest first, one per day."""
    body = {'collections': ['sentinel-2-l2a'], 'bbox': dam.box, 'datetime': f'{start}T00:00:00Z/{end}T23:59:59Z', 'limit': 100,
            'query': {'grid:code': {'eq': dam.tile}, 'eo:cloud_cover': {'lt': max_cloud}}}
    url, found = SEARCH, {}
    while url:
        reply = requests.post(url, json=body, timeout=60)
        reply.raise_for_status()
        page = reply.json()
        for item in page['features']:
            found[item['properties']['datetime'][:10]] = item
        following = next((link for link in page.get('links', []) if link['rel'] == 'next'), None)
        url, body = (following['href'], following.get('body', body)) if following else (None, None)
    return [found[day] for day in sorted(found)]


def window(href, box, resampling):
    """Read the box from a remote image, on a 20 m grid."""
    with rasterio.open(href) as image:
        left, bottom, right, top = transform_bounds('EPSG:4326', image.crs, *box)
        # Snap to the grid, so that every image gives exactly the same pixels
        left, bottom = np.floor(np.array([left, bottom]) / PIXEL) * PIXEL
        right, top = np.ceil(np.array([right, top]) / PIXEL) * PIXEL
        shape = (round((top - bottom) / PIXEL), round((right - left) / PIXEL))
        return image.read(1, window=from_bounds(left, bottom, right, top, image.transform), out_shape=shape, resampling=resampling)


def read(item, dam):
    """Green and shortwave infrared light, and what could not be seen."""
    properties, assets = item['properties'], item['assets']
    green = window(assets['green']['href'], dam.box, Resampling.average).astype('float32')
    infrared = window(assets['swir16']['href'], dam.box, Resampling.nearest).astype('float32')
    classes = window(assets['scl']['href'], dam.box, Resampling.nearest)
    hidden = np.isin(classes, CLOUDY) | (green == 0)
    # Since 2022, ESA adds 1000 to every value. Some copies already removed it.
    baseline = float(properties.get('s2:processing_baseline', 0))
    if baseline >= 4 and not properties.get('earthsearch:boa_offset_applied', False):
        green, infrared = green - 1000, infrared - 1000
    return np.clip(green, 1, None), np.clip(infrared, 1, None), hidden
