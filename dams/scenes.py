"""Find satellite images and read the few pixels that matter.

Sentinel-2 images sit in a public archive as cloud-optimised files, so a program
can read a small window of an 800 MB scene without downloading the rest.
"""
import time
from itertools import groupby

import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

from .places import Dam

SEARCH = 'https://earth-search.aws.element84.com/v1/search'
PIXEL = 20  # metres
CLOUDY = (0, 1, 3, 8, 9, 10, 11)  # no data, defective, shadow, cloud, cirrus, and snow, which looks like water


def search(dam: Dam, start, end, max_cloud=70):
    """Images of the dam between two dates, as (day, images of that day), oldest first."""
    body = {'collections': ['sentinel-2-l2a'], 'bbox': dam.box, 'datetime': f'{start}T00:00:00Z/{end}T23:59:59Z', 'limit': 100,
            'query': {'grid:code': {'in': list(dam.tiles)}, 'eo:cloud_cover': {'lt': max_cloud}}}
    url, found = SEARCH, []
    while url:
        reply = ask(url, body)
        found += [slim(item) for item in reply['features']]
        following = next((link for link in reply.get('links', []) if link['rel'] == 'next'), None)
        url, body = (following['href'], following.get('body', body)) if following else (None, None)
    found.sort(key=lambda item: (item['day'], item['id']))
    return [(day, list(items)) for day, items in groupby(found, key=lambda item: item['day'])]


def ask(url, body, tries=5):
    """The archive is free and sometimes busy: wait a little longer after each refusal."""
    for attempt in range(tries):
        try:
            reply = requests.post(url, json=body, timeout=60)
            reply.raise_for_status()
            return reply.json()
        except requests.RequestException:
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)


def slim(item):
    """Keep what is needed to read an image, out of a very long description."""
    properties, assets = item['properties'], item['assets']
    return {'id': item['id'], 'day': properties['datetime'][:10],
            **{band: assets[band]['href'] for band in ('green', 'swir16', 'scl')}}


def window(href, box, resampling):
    """Read the box from a remote image, on a 20 m grid. Parts outside the image are 0."""
    with rasterio.open(href) as image:
        left, bottom, right, top = transform_bounds('EPSG:4326', image.crs, *box)
        # Snap to the grid, so that every image gives exactly the same pixels
        left, bottom = np.floor(np.array([left, bottom]) / PIXEL) * PIXEL
        right, top = np.ceil(np.array([right, top]) / PIXEL) * PIXEL
        result = np.zeros((round((top - bottom) / PIXEL), round((right - left) / PIXEL)), 'float32')
        inside = max(left, image.bounds.left), max(bottom, image.bounds.bottom), min(right, image.bounds.right), min(top, image.bounds.top)
        if inside[0] >= inside[2] or inside[1] >= inside[3]:
            return result
        row, column = round((top - inside[3]) / PIXEL), round((inside[0] - left) / PIXEL)
        height, width = round((inside[3] - inside[1]) / PIXEL), round((inside[2] - inside[0]) / PIXEL)
        result[row:row + height, column:column + width] = image.read(
            1, window=from_bounds(*inside, image.transform), out_shape=(height, width), resampling=resampling)
        return result


def shift(infrared):
    """Since 2022, ESA adds 1000 to every value, and some copies already removed it.

    The description of an image is sometimes wrong about this (February 2025), which made
    full lakes look empty. The image itself does not lie: deep water is almost black, so
    if even the darkest pixels are near 1000, the 1000 is still there.
    """
    return 1000 if infrared.size and np.percentile(infrared, .1) >= 900 else 0


def read(items, dam: Dam):
    """Green and shortwave infrared light on one day, and what could not be seen.

    A lake can sit on two neighbouring images: the second fills the holes of the first.
    """
    together = None
    for item in items:
        green = window(item['green'], dam.box, Resampling.average)
        infrared = window(item['swir16'], dam.box, Resampling.nearest)
        hidden = np.isin(window(item['scl'], dam.box, Resampling.nearest), CLOUDY) | (green == 0)
        extra = shift(infrared[green > 0])
        layers = np.clip(green - extra, 1, None), np.clip(infrared - extra, 1, None), hidden
        if together is None:
            together = layers
        else:
            holes = together[2]
            together = tuple(np.where(holes, new, old) for new, old in zip(layers, together))
    return together
