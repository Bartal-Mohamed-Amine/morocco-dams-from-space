"""First test: does the satellite agree with the official figures for Al Massira?"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from dams.scenes import AL_MASSIRA, read, search
from dams.water import Curve, area, basin, honest_errors, largest, match, water

matplotlib.use('Agg')
import matplotlib.pyplot as plt

start, end = sys.argv[1:3] if len(sys.argv) > 2 else ('2025-01-01', '2026-12-24')
out = Path('results')
out.mkdir(exist_ok=True)
dam = AL_MASSIRA


def measure(item):
    try:
        green, infrared, hidden = read(item, dam)
    except Exception as problem:  # one broken file must not stop the other hundred
        print('skipped', item['id'], problem)
        return None
    return item['properties']['datetime'][:10], water(green, infrared) & ~hidden, hidden


items = search(dam, start, end)
print(len(items), 'images found')
with ThreadPoolExecutor(8) as pool:
    seen = [r for r in pool.map(measure, items) if r]
clear = [m for _, m, h in seen if h.mean() < .05]
where = basin(clear)
rows = [(day, area(mask, hidden, where), mask & where) for day, mask, hidden in seen]
rows = [r for r in rows if r[1] is not None]
days = np.array([np.datetime64(r[0]) for r in rows])
areas = np.array([r[1] for r in rows])
print(len(rows), 'usable;', 'basin', round(where.sum() * 4e-4, 1), 'km2')

official = pd.read_csv('data/official.csv', parse_dates=['date']).query('dam == @dam.name')
pairs = match(days, areas, [(np.datetime64(d, 'D'), v) for d, v in zip(official['date'], official['volume_mm3'])])
curve = Curve().fit([p[1] for p in pairs], [p[2] for p in pairs])
guess, true = honest_errors(pairs)
report = {
    'images': len(items), 'usable': len(rows), 'pairs': len(pairs), 'exponent': curve.b,
    'mean_error_mm3': float(np.abs(guess - true).mean()), 'mean_error_percent': float(100 * np.abs(guess / true - 1).mean()),
    'error_percent_of_capacity': float(100 * np.abs(guess - true).mean() / dam.capacity),
    'checks': [{'date': str(p[0]), 'area_km2': p[1], 'official': p[2], 'satellite': float(g)} for p, g in zip(pairs, guess)],
}
(out / 'report.json').write_text(json.dumps(report, indent=1))
pd.DataFrame({'date': days, 'area_km2': areas.round(2), 'volume_mm3': curve.predict(areas).round(1)}).to_csv(out / 'al_massira.csv', index=False)
print(json.dumps(report, indent=1))

low, high = int(areas.argmin()), int(areas.argmax())
figure, (left, right) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={'width_ratios': [1, 1.4]})
picture = np.ones((*where.shape, 3)) * [.96, .94, .90]
picture[rows[high][2]] = [.55, .78, .92]
picture[rows[low][2]] = [.05, .25, .50]
left.imshow(picture)
left.set_title(f'Dark: {rows[low][0]}. Light: {rows[high][0]}')
left.axis('off')
right.plot(days, curve.predict(areas), '.-', label='Satellite')
right.plot(official['date'], official['volume_mm3'], 'o', mfc='none', label='Official')
right.set_ylabel('Million m³')
right.legend()
figure.tight_layout()
figure.savefig(out / 'al_massira.png', dpi=110)
