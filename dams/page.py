"""Everything the public page needs, in one small file."""
import base64

import numpy as np
import pandas as pd

from .places import DAMS
from .volumes import weekly


def picture(rings, side=260):
    """A small image of the lake. Each pixel holds the lake size, in 1/250 of the largest, at which it gets wet."""
    rows, columns = np.where(rings > 0)
    rings = rings[rows.min():rows.max() + 1, columns.min():columns.max() + 1]
    order = np.argsort(-rings.ravel(), kind='stable')
    order = order[rings.ravel()[order] > 0]
    level = np.full(rings.size, np.nan)
    level[order] = 1 + np.floor(249 * np.arange(len(order)) / len(order))
    level = level.reshape(rings.shape)
    step = max(1, int(np.ceil(max(level.shape) / side)))
    height, width = (int(np.ceil(n / step)) for n in level.shape)
    padded = np.full((height * step, width * step), np.nan)
    padded[:level.shape[0], :level.shape[1]] = level
    blocks = padded.reshape(height, step, width, step).swapaxes(1, 2).reshape(height, width, -1)
    share = np.isfinite(blocks).mean(axis=2)
    middle = np.where(share >= .4, np.nansum(blocks, axis=2) / np.maximum(np.isfinite(blocks).sum(axis=2), 1), 0)
    return {'width': width, 'height': height, 'metres': step * 20, 'levels': base64.b64encode(middle.round().astype('uint8').tobytes()).decode()}


def page(volumes, reports, folder, forecasts, scores):
    size, volume = weekly(volumes, column='area_km2'), weekly(volumes)
    clean = lambda values, digits: [None if pd.isna(x) else round(float(x), digits) for x in values]
    dams = []
    for dam in DAMS:
        report, rows = reports[dam.name], volumes[volumes['dam'] == dam.name]
        last = rows.iloc[-1]
        dams.append({
            'name': dam.name, 'at': [round((dam.box[1] + dam.box[3]) / 2, 3), round((dam.box[0] + dam.box[2]) / 2, 3)],
            'largest_km2': report['basin_km2'], 'images': int(len(rows)), 'error_percent': round(report['mean_error_percent'], 1),
            'official_used': report['official_figures_used'], 'last': {'date': last['date'], 'volume': float(last['volume_mm3']), 'area': round(float(last['area_km2']), 1)},
            'area': clean(size[dam.name], 2), 'volume': clean(volume[dam.name], 0),
            'surest_km2': [round(min(c['area_km2'] for c in report['checks']), 1), round(max(c['area_km2'] for c in report['checks']), 1)],
            'forecast': [{'day': str(f.for_day)[:10], 'low': round(f.low), 'middle': round(f.middle), 'high': round(f.high)}
                         for f in forecasts[forecasts['dam'] == dam.name].itertuples()],
            'picture': picture(np.load(folder / f'{dam.key}.npz')['rings'])})
    return {'updated': str(volumes['date'].max()), 'weeks': [str(d.date()) for d in volume.index], 'dams': dams, 'scores': scores}
