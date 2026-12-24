# Morocco's dams, seen from space

Work in progress. First test: measure the water in Al Massira, one of Morocco's largest reservoirs, from free Sentinel-2 images, and compare it with the volumes the ministry publishes.

```bash
pip install -r requirements.txt
python -m pytest
python one_dam.py    # needs internet, writes to results/
```

Official volumes come from the ministry's daily bulletin (Maa Dialna), as quoted by the press: see [`data/official.csv`](data/official.csv), with ten dams from April 2025 to December 2026. The ministry revised some capacities during 2026, so volumes before and after may not follow exactly the same curve. Images: Copernicus Sentinel-2, through Earth Search on AWS.
