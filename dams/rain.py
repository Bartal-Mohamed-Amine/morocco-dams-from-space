"""Daily rain in the mountains above each dam, from Open-Meteo (ERA5 reanalysis)."""
import time

import pandas as pd
import requests

ARCHIVE = 'https://archive-api.open-meteo.com/v1/archive'


def rain(dams, start, end, tries=6):
    """One row per dam and day, in millimetres. The last five days are not published yet."""
    query = {'latitude': ','.join(str(d.rain_at[0]) for d in dams), 'longitude': ','.join(str(d.rain_at[1]) for d in dams),
             'start_date': start, 'end_date': end, 'daily': 'precipitation_sum', 'timezone': 'Africa/Casablanca'}
    for attempt in range(tries):
        reply = requests.get(ARCHIVE, params=query, timeout=120)
        if reply.ok:
            break
        time.sleep(20 * (attempt + 1))  # the free service counts calls per minute
    reply.raise_for_status()
    places = reply.json()
    places = places if isinstance(places, list) else [places]
    tables = [pd.DataFrame({'dam': dam.name, 'date': place['daily']['time'], 'rain_mm': place['daily']['precipitation_sum']})
              for dam, place in zip(dams, places)]
    return pd.concat(tables, ignore_index=True).dropna()
