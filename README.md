# Morocco's dams, seen from space

How much water is left behind ten of Morocco's largest dams? This project measures it from free satellite images, every week since 2017.

**[Open the map](https://bartal-mohamed-amine.github.io/morocco-dams-from-space/)** and drag the timeline to watch the drought, then the floods of 2026.

[![Three of the ten lakes in January 2024, with their dry beds](docs/page.png)](https://bartal-mohamed-amine.github.io/morocco-dams-from-space/)

## What it shows

In January 2024, the ten lakes held 2.5 billion m³. In May 2026 they held 9.2 billion.

Against the volumes published by the ministry, the average error per lake goes from 2% to 16%:

| Lake | Average error | Official figures used |
|---|---|---|
| Idriss Ier | 2.2% | 11 |
| Bin El Ouidane | 2.9% | 17 |
| Mansour Eddahbi | 3.2% | 15 |
| Al Massira | 5.1% | 13 |
| Oued El Makhazine | 5.1% | 9 |
| Sidi Mohammed Ben Abdellah | 7.2% | 6 |
| Al Wahda | 8.6% | 7 |
| Hassan II | 8.9% | 12 |
| Dar Khrofa | 11.5% | 8 |
| Ahmed El Hansali | 16.0% | 9 |

Each official figure is checked with a curve that never saw it, nor any other figure from the same ten days.

## From light to water

1. **Find the water.** It reflects green light and absorbs infrared.
2. **Rank the ground.** A lake fills like a bathtub, so the pixels that are wet most often are the lowest.
3. **Find the water level** that best explains each image. This works even when clouds hide a part of the lake.
4. **Compare with the weeks around.** Muddy water can make a full lake look empty for a few images. A lake that really empties stays empty.
5. **Turn the area into a volume**, with a curve fitted on official figures.

Two surprises on the way. Snow on the Atlas looks exactly like water. And in February 2025 several lakes seemed to vanish on the same day: the archive described those images wrongly, so the code now reads the correction from the image itself.

## Every Monday

```mermaid
flowchart LR
  A[New satellite images] --> B[Lake areas<br>Spark]
  B --> C[Volumes] --> D[Forecast<br>LightGBM] --> E[Map]
  R[Rain] --> D
```

Dagster runs the steps in order, tries again when a server is busy, and stops if a lake has had no image for two months. Everything runs in Docker, on GitHub's machines. The results are kept on the [`results`](../../tree/results) branch, which the map reads.

Ten lakes a week do not need Spark: one machine is enough. It is here because reading images is the slow part and each one is independent, so the same code can measure hundreds of lakes on a cluster.

## The forecast

It predicts the volume 4, 8 and 12 weeks ahead from the current level, the recent change, the season and the rain. Each year since September 2020 was predicted by a model that knew only the years before.

| Average error per lake, million m³ | 4 weeks | 8 weeks | 12 weeks |
|---|---|---|---|
| This forecast | 32 | 53 | 70 |
| "A usual season" | 33 | 54 | 70 |
| "Nothing changes" | 36 | 60 | 81 |
| Truth inside the announced range (goal: 80%) | 81% | 80% | 75% |

So it is better than assuming that nothing changes, and barely better than the usual season. Dams depend on a few storms that nobody can see two months ahead. The range is the useful part.

## Limits

- Only 6 to 17 official figures per lake could be matched with images, all from April 2025 to December 2026.
- The driest years are below the smallest official figures, so those volumes are extrapolated and less certain.
- The ministry revised some capacities during 2026, because dams slowly fill with mud. One curve per lake ignores this.
- Clouds can hide a lake for weeks, mostly in winter, when it matters most.
- Rain is read at one point above each dam, not over the whole basin.

## Run it

```bash
docker build -t dams .
docker run --rm dams python -m pytest                 # the tests, no internet needed
git worktree add history results                      # the nine years already measured
docker run --rm -v "$PWD/history/results:/lake" dams  # this week's update
```

To see the pipeline as a graph: `LAKE=history/results dagster dev -m dams.pipeline`. To measure a lake again from the start: `python backfill.py al_massira 2017-01-01`.

## Data

Images: Copernicus Sentinel-2, through Earth Search on AWS. Rain: Open-Meteo, from Copernicus ERA5. Official volumes: the ministry's daily bulletin (Maa Dialna), as quoted by the press, in [`data/official.csv`](data/official.csv). Coastline: Natural Earth.

MIT license.
