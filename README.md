# Bangkok next-day PM2.5 forecasting

Forecasts tomorrow's PM2.5 at 12 monitoring stations in Bangkok, and keeps forecasting when a station's sensor breaks.

**Main result:** when a sensor is down, a "virtual sensor" rebuilt from neighbouring stations recovers **84%** of the lost accuracy.

![Forecast error with the sensor working and broken](figures/fig2_sensor_outage.png)

## Results

Tested once on January to June 2023 (2,084 forecasts), after all choices were made on 2022 data.

| Situation | Mean absolute error (µg/m³) |
|---|---|
| Simple rule: tomorrow = today | 5.78 |
| **Lasso model, sensor working** | **5.55** |
| Sensor down, no neighbours | 9.47 |
| **Sensor down, virtual sensor** | **6.16** |

- With a working sensor, the 4% gain over the simple rule is **not statistically significant**.
- The 80% ranges cover 79.8% of outcomes with the sensor working, and 72.8% with it down.
- A random train-test split makes a Random Forest look 31% better than the simple rule. On an honest, time-ordered test it is only 1.8% better.

## How it works

One command runs the whole pipeline: check raw data, clean it, build features with leakage checks, compare 34 regression and 11 classification settings, train, evaluate and predict. Details are in [docs/PIPELINE.md](docs/PIPELINE.md).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest                      # checks the saved models
python run_pipeline.py      # rebuilds everything, about 3-4 minutes
python -m pm25.predict --station 05T --date 2023-02-10 --sensor-down
```

Use Python 3.12 or newer. Keep scikit-learn at 1.9.1, because the saved models depend on it.

To re-run the research notebooks, install `requirements-dev.txt`, open `notebooks/` and run 1, then 2 or 3. Notebook 1 creates the files the others read.

## Limits

- It replays historical days up to June 2023. It is not a live forecast.
- It uses today's weather, not tomorrow's weather forecast.

## Data

- PM2.5 readings: Pollution Control Department, through [data.go.th](https://data.go.th/en/dataset/air-quality-bangkok-metropolitan-region1)
- Weather: [Open-Meteo](https://open-meteo.com/) historical archive (CC BY 4.0)

## Team

Course project for Computer Programming for Data Science and AI at the Asian Institute of Technology, 2026.

- **Ahmad Jawid Fedayi:** all the machine learning: data preparation, experiments, models, testing and this pipeline
- **Han Htoo Zaw:** web app, deployment and reporting (not in this repository)
