# Morocco's dams, seen from space

Can free satellite images tell how much water is left behind a dam? First test: Al Massira, one of Morocco's largest reservoirs.

![Al Massira nearly empty and nearly full, and its volume over two years](docs/al_massira.png)

**Yes, within 27 million m³ on average, about 1% of the reservoir's capacity.** The lake grew from 11 km² in February 2025 to 74 km² in May 2026.

## How it works

1. Find every Sentinel-2 image of the lake since January 2025: 146 images.
2. Mark the water. It reflects green light and absorbs infrared.
3. Rank the pixels from the bottom of the lake to its edge. A lake fills like a bathtub, so the pixels that are wet most often are the lowest.
4. Find the water level that best explains each image. This works even when clouds hide a part of the lake. 110 images pass the checks.
5. Turn the area into a volume with a curve fitted on official figures.

Each official figure is compared with a curve that never saw it, nor any other figure from the same ten days.

## Limits

- Only 10 official figures fall within three days of an image, and 7 of them are from when the lake was fairly full.
- It is weaker when the lake is low: at 73.5 million m³ the satellite says 101.
- The rules that reject bad images were written while looking at this lake. The other dams will be the real test.
- An image where the bottom of the lake looks dry is refused, so a lake that truly dried up would be missed.

## Run it

```bash
pip install -r requirements.txt
python -m pytest
python one_dam.py    # needs internet, writes to results/
```

GitHub runs the same thing on every push and keeps the output on the [`results`](../../tree/results) branch.

## Data

Official volumes come from the ministry's daily bulletin (Maa Dialna), as quoted by the press: see [`data/official.csv`](data/official.csv), with ten dams from April 2025 to December 2026. The ministry revised some capacities during 2026, so volumes before and after may not follow exactly the same curve. Images: Copernicus Sentinel-2, through Earth Search on AWS.
