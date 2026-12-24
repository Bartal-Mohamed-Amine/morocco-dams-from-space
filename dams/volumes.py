"""From areas to volumes, day by day."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .places import DAMS
from .water import Curve, believable


def curve_of(report):
    curve = Curve()
    curve.log_a, curve.b = report['curve']['log_a'], report['curve']['b']
    return curve


def reports(folder):
    return {dam.name: json.loads((Path(folder) / f'{dam.key}.json').read_text()) for dam in DAMS}


def volumes(areas, reports):
    """One row per believable image. `inside` says if official figures cover this size of lake."""
    tables = []
    for name, rows in areas.sort_values('date').groupby('dam'):
        kept = believable(dict(zip(rows['date'].astype(str), rows['area_km2'])))
        sizes = np.array(list(kept.values()))
        checked = [c['area_km2'] for c in reports[name]['checks']]
        tables.append(pd.DataFrame({
            'dam': name, 'date': list(kept), 'area_km2': sizes, 'volume_mm3': curve_of(reports[name]).predict(sizes).round(1),
            'inside': (sizes >= .95 * min(checked)) & (sizes <= 1.05 * max(checked))}))
    return pd.concat(tables, ignore_index=True)


def weekly(volumes, most_gap=75, column='volume_mm3'):
    """Volume of every dam each Monday, drawn between the images around it. Dams are columns."""
    table = volumes.assign(date=pd.to_datetime(volumes['date'])).pivot_table(index='date', columns='dam', values=column)
    days = pd.date_range(table.index.min(), table.index.max(), freq='D')
    result = {}
    for dam in table:
        seen = table[dam].dropna()
        full = seen.reindex(days).interpolate('time', limit_area='inside')
        # The last image still speaks for a few days
        full = full.fillna(seen.reindex(days).ffill(limit=14))
        spot = pd.Series(seen.index, seen.index).reindex(days)
        gap = (spot.bfill() - spot.ffill()).dt.days
        result[dam] = full.where(~(gap > most_gap))
    return pd.DataFrame(result)[lambda t: t.index.dayofweek == 0]
