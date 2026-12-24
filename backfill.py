"""Measure one lake on every image since the satellites were launched, then compare with the official figures.

    python backfill.py al_massira 2017-01-01
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from dams.places import DAMS
from dams.scenes import PIXEL, read, search
from dams.water import Curve, Looks, believable, honest_errors, match, survey, water

matplotlib.use('Agg')
import matplotlib.pyplot as plt

dam = next(d for d in DAMS if d.key == sys.argv[1])
start = sys.argv[2] if len(sys.argv) > 2 else '2017-01-01'
out = Path('results')
out.mkdir(exist_ok=True)


def look(scene):
    day, items = scene
    for attempt in range(3):
        try:
            green, infrared, hidden = read(items, dam)
            return day, water(green, infrared) & ~hidden, hidden
        except Exception as problem:
            error = problem
    print('skipped', day, error)  # one broken file must not stop the thousand others


scenes = search(dam, start, date.today())
looks = None
with ThreadPoolExecutor(12) as pool:
    for i in range(0, len(scenes), 48):  # in batches, to keep the memory low
        for seen in filter(None, pool.map(look, scenes[i:i + 48])):
            looks = looks or Looks(seen[1].shape)
            looks.add(*seen)
where, rank, every = survey(looks)
found = believable(every)
days, areas = np.array(list(found), 'datetime64[D]'), np.array(list(found.values()))

np.savez_compressed(out / f'{dam.key}.npz', rings=np.where(where, np.ceil(rank * 65535), 0).astype('uint16'))
# Every area is kept: tomorrow's images can confirm one that looks strange today
pd.DataFrame({'dam': dam.name, 'date': list(every), 'area_km2': np.round(list(every.values()), 3)}).to_csv(out / f'{dam.key}.csv', index=False)

official = pd.read_csv('data/official.csv', parse_dates=['date']).query('dam == @dam.name').sort_values('date')
pairs = match(days, areas, [(np.datetime64(d, 'D'), v) for d, v in zip(official['date'], official['volume_mm3'])])
pairs = [p for p in pairs if p[1] > 0]
curve = Curve().fit([p[1] for p in pairs], [p[2] for p in pairs])
guess, true = honest_errors(pairs)
report = {
    'dam': dam.name, 'days_with_images': len(scenes), 'days_used': len(days), 'first_day': str(days[0]), 'last_day': str(days[-1]),
    'basin_km2': round(float(where.sum() * PIXEL ** 2 / 1e6), 2), 'smallest_km2': float(areas.min()), 'largest_km2': float(areas.max()),
    'curve': {'log_a': float(curve.log_a), 'b': float(curve.b)}, 'official_figures_used': len(pairs),
    'mean_error_mm3': float(np.abs(guess - true).mean()), 'mean_error_percent': float(100 * np.abs(guess / true - 1).mean()),
    'checks': [{'date': str(p[0]), 'area_km2': round(p[1], 2), 'official': p[2], 'satellite': round(float(g), 1)} for p, g in zip(pairs, guess)],
}
(out / f'{dam.key}.json').write_text(json.dumps(report, indent=1))
print(json.dumps({k: v for k, v in report.items() if k != 'checks'}, indent=1))

figure, (left, right) = plt.subplots(1, 2, figsize=(14, 4.5), gridspec_kw={'width_ratios': [1, 2]})
left.imshow(np.where(where, rank, np.nan), cmap='Blues', vmin=-.3)
left.set_title(dam.name)
left.axis('off')
right.plot(days, curve.predict(areas), '.-', ms=3, lw=1, label='Satellite')
right.plot(official['date'], official['volume_mm3'], 'o', mfc='none', label='Official')
right.set_ylabel('Million m³')
right.legend()
figure.tight_layout()
figure.savefig(out / f'{dam.key}.png', dpi=70)
