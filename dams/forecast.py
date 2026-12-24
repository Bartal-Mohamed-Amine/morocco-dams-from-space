"""How much water in 4, 8 and 12 weeks?

Everything is a change, as a share of the largest volume seen in that lake, so that ten
lakes of very different sizes can teach one model.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

WEEKS = (4, 8, 12)
LEVELS = (.1, .5, .9)
FEATURES = ['full', 'change_4', 'change_12', 'rain_14', 'rain_30', 'rain_90', 'usual_rain_90', 'usual_change', 'sin', 'cos']


def known(volumes, mondays):
    """The last volume seen on or before each Monday. Drawing a line to the next image would be cheating."""
    table = volumes.assign(date=pd.to_datetime(volumes['date'])).pivot_table(index='date', columns='dam', values='volume_mm3')
    return table.reindex(table.index.union(mondays)).ffill().reindex(mondays)


def frame(weekly, volumes, rain, weeks, late=5):
    """One row per dam and Monday. `late`: rain is published some days after it falls."""
    scale = weekly.max()
    now, truth = known(volumes, weekly.index) / scale, weekly / scale
    wet = rain.assign(date=pd.to_datetime(rain['date'])).pivot_table(index='date', columns='dam', values='rain_mm').shift(late)
    rains = {days: wet.rolling(days).sum().reindex(weekly.index) for days in (14, 30, 90)}
    rows = []
    for dam in weekly:
        rows.append(pd.DataFrame({
            'dam': dam, 'date': weekly.index, 'scale': scale[dam], 'full': now[dam].values,
            'change_4': now[dam].diff(4).values, 'change_12': now[dam].diff(12).values,
            **{f'rain_{d}': rains[d][dam].values for d in rains},
            'target': (truth[dam].shift(-weeks) - now[dam]).values}))
    table = pd.concat(rows, ignore_index=True)
    angle = 2 * np.pi * table['date'].dt.dayofyear / 365.25
    return table.assign(sin=np.sin(angle), cos=np.cos(angle)).dropna(subset=['full'])


def usual(table, past, column):
    """What this lake usually does at this time of the year, from past years only (three weeks around)."""
    past = past.dropna(subset=[column])
    day, result = past['date'].dt.dayofyear.values, np.full(len(table), np.nan)
    for (dam, today), rows in table.groupby(['dam', table['date'].dt.dayofyear]).indices.items():
        away = np.abs(day - today)
        near = past[column].values[(past['dam'].values == dam) & (np.minimum(away, 365 - away) <= 21)]
        if len(near):
            result[rows] = np.median(near)
    return result


def prepare(table, past):
    return table.assign(usual_change=usual(table, past, 'target'), usual_rain_90=usual(table, past, 'rain_90'))


def train(past):
    past = prepare(past, past).dropna(subset=['target'])
    return [lgb.LGBMRegressor(objective='quantile', alpha=level, n_estimators=150, learning_rate=.04, num_leaves=8, min_child_samples=60,
                              subsample=.7, subsample_freq=1, colsample_bytree=.7, reg_lambda=5, random_state=0, n_jobs=2, verbose=-1)
            .fit(past[FEATURES], past['target']) for level in LEVELS]


def predict(models, table, margin=0.0):
    guesses = np.sort(np.column_stack([m.predict(table[FEATURES]) for m in models]), axis=1)
    return np.clip(guesses + table[['full']].values + [-margin, 0, margin], 0, 1.02)


def margin(results, promise=0.8):
    """How much wider the range must be to have kept its promise in the past: 8 times out of 10."""
    outside = np.maximum(results['low'] - results['truth'], results['truth'] - results['high'])
    return max(0.0, float(np.quantile(outside, promise)))


def backtest(weekly, volumes, rain, weeks, first=2020):
    """Every hydrological year (from September) is forecast by a model that knows only the years before."""
    table, results = frame(weekly, volumes, rain, weeks), []
    for year in range(first, weekly.index.max().year + 1):
        start, end = pd.Timestamp(year, 9, 1), pd.Timestamp(year + 1, 9, 1)
        # A target that falls after the start was not known yet
        past = table[table['date'] <= start - pd.Timedelta(weeks=weeks)]
        test = prepare(table[(table['date'] >= start) & (table['date'] < end)], past).dropna(subset=['target'])
        if len(test):
            low, middle, high = predict(train(past), test).T
            wider = margin(pd.concat(results)) if results else 0.0
            results.append(test.assign(wide_low=np.clip(low - wider, 0, None), wide_high=high + wider, year=year, low=low, middle=middle, high=high, truth=test['full'] + test['target'],
                                       same=test['full'], season=(test['full'] + test['usual_change'].fillna(0)).clip(0, 1.02)))
    return pd.concat(results, ignore_index=True)


def score(results):
    """Mean error in millions of cubic metres per dam, for the model and two simple guesses."""
    error = lambda column: float(((results[column] - results['truth']).abs() * results['scale']).mean())
    return {'model': error('middle'), 'no_change': error('same'), 'usual_season': error('season'),
            'inside_range': float(results['truth'].between(results['wide_low'], results['wide_high'])[results['year'] > results['year'].min()].mean()),
            'forecasts': len(results)}


def ahead(weekly, volumes, rain, weeks, past_results):
    """Today's forecast for every dam, by a model that learned from all the years."""
    table = frame(weekly, volumes, rain, weeks)
    past = table.dropna(subset=['target'])
    today = prepare(table[table['date'] == table['date'].max()], past)
    low, middle, high = predict(train(past), today, margin(past_results)).T
    return pd.DataFrame({'dam': today['dam'].values, 'made_on': today['date'].values, 'for_day': today['date'].values + np.timedelta64(7 * weeks, 'D'), 'weeks': weeks,
                         'low': low * today['scale'].values, 'middle': middle * today['scale'].values, 'high': high * today['scale'].values})
