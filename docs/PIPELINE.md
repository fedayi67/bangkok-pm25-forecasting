# Bangkok next-day PM2.5: end-to-end ML pipeline

This folder turns the three final-stage notebooks into one pipeline that runs from the raw data files to saved, evaluated models, with a single command. The notebooks stay the place for the research experiments (rolling seasons, noisy/drifting sensors, leave-one-station-out, Kaggle-style comparison); this pipeline is the **production path** that a web app uses.

```
python run_pipeline.py
```

It takes about 4 minutes and reproduces the notebooks' test results exactly (step 5 prints the check).

## The pipeline

```
data/raw/  ──►  1 collect  ──►  2 preprocess  ──►  3 features  ──►  4 train  ──►  5 evaluate  ──►  6 predict
 PM2.5 CSVs      check files     clean, calendar,    lags, weather,     choose on      score once      Forecaster
 weather CSV     (or download    leak-free gap       neighbours,        Jan–Jun 2022,  on Jan–Jun      class used
                 the weather)    fill, join weather  target, leak       refit on       2023, compare   by the app
                                                     checks             2020–2022      with notebooks
```

| Step | File | What it does | Output |
|---|---|---|---|
| 1. Collect | `pm25/collect.py` | Checks the raw files. `--download-weather` re-downloads weather from the Open-Meteo archive API (same method as `Data Acquire for Project.ipynb`). | – |
| 2. Preprocess | `pm25/preprocess.py` | Cleans the yearly PM2.5 files (negative readings → missing, 29 June 2021 date fix), puts all 12 stations on a full daily calendar, fills missing readings **for inputs only** from the same day's neighbours, joins weather. | `data/processed/pm25_weather_daily_clean.csv` |
| 3. Features | `pm25/features.py` | Own PM2.5 history, calendar, weather, station identity, neighbour features; target = tomorrow's **measured** PM2.5. Runs three leakage checks and stops if any fails. | `data/processed/pm25_features.csv` |
| 4. Train | `pm25/train.py` | Tries 34 regression and 11 classification settings, chooses on Jan–Jun 2022, refits the winners on 2020–2022 and saves them. | `models/*.joblib`, `models/model_card.json` |
| 5. Evaluate | `pm25/evaluate.py` | Scores everything once on Jan–Jun 2023 against the baselines, and checks the numbers match the notebooks. | `reports/test_metrics.json`, `reports/test_predictions.csv` |
| 6. Predict | `pm25/predict.py` | Loads the saved models and makes a forecast for any station and date. | – |

Run part of it with `--from`, e.g. `python run_pipeline.py --from train` (earlier outputs must exist).

## Saved models

| File | Model | Chosen how |
|---|---|---|
| `forecaster.joblib` | Lasso (α = 0.05), tomorrow's PM2.5 | lowest validation MAE of 34 settings across Ridge, Lasso, KNN, SVR, Random Forest, Gradient Boosting |
| `outage_forecaster.joblib` | Random Forest on weather + neighbours | backup for a broken sensor; the virtual sensor won on validation, so this one is kept only for comparison |
| `interval_models.joblib` | 10th/90th-percentile Gradient Boosting + conformal widening | gives an 80% range around each forecast |
| `warning_classifier.joblib` | Logistic regression (C = 0.01), "will tomorrow exceed 37.5?" | highest validation PR-AUC; two thresholds chosen on validation |
| `outage_classifier.joblib` | Random Forest classifier, same question with the sensor down | as in notebook 3 |

`model_card.json` lists every choice, the training and validation dates, and the validation scores.

## Test results (Jan–Jun 2023, 2,084 forecasts)

| | MAE (µg/m³) |
|---|---|
| Persistence (tomorrow = today) | 5.78 |
| **Lasso, sensor working** | **5.55** |
| Sensor down, no neighbours | 9.47 |
| Sensor down, neighbour-only model | 6.75 |
| **Sensor down, virtual sensor** | **6.16** (recovers 84% of the lost accuracy) |

The 80% ranges cover 79.8% of outcomes with the sensor working and 72.8% with it down. Warnings: the classifier has F1 0.80 at the balanced threshold, and catches 91% of polluted days at the public-health threshold.

## Using the model from an app (for the deployment)

```python
from pm25.predict import Forecaster

fc = Forecaster()                                       # load once at app start-up
fc.forecast("05T", "2023-02-10")                        # one station, sensor working
fc.forecast("05T", "2023-02-10", sensor_down=True)      # pretend the station's sensor is broken
fc.forecast_city("2023-02-10")                          # all 12 stations as a pandas table
fc.date_range                                           # first and last date available
```

`forecast()` returns a dictionary like this:

```json
{
  "station_id": "05T", "station_name": "Thai Meteorological Department Bangna",
  "issued_on": "2023-02-10", "forecast_for": "2023-02-11", "sensor_down": false,
  "method": "Lasso on the station's own readings, weather and calendar",
  "pm25_today": 16.0, "forecast_pm25": 17.9, "interval_80pct": [12.1, 22.3],
  "above_standard_37.5": false, "warning_probability": 0.044, "warning": "No warning",
  "actual_pm25_tomorrow": 16.0, "seen_in_training": false
}
```

- `warning` is `"WARNING: high-pollution day likely"` above the balanced threshold, `"CAUTION: possible high-pollution day"` above the public-health threshold, otherwise `"No warning"`.
- With `sensor_down=True` the station's own readings for the last 7 days are ignored and rebuilt from its neighbours (the virtual sensor).
- `actual_pm25_tomorrow` lets the app show the forecast next to what really happened (`None` if it was not measured).
- Use dates in **2023** for the demo: earlier dates were part of the training data (`seen_in_training` says so).

From the command line: `python -m pm25.predict --station 05T --date 2023-02-10 --sensor-down`, or leave out `--station` for all 12 stations.

## Setup

```
pip install -r requirements.txt
python run_pipeline.py
```

Tested with Python 3, scikit-learn 1.9.1, pandas 3.0. The `models/` folder is already filled, so the app can use `Forecaster` without re-running the pipeline.

## Limitations

- The app replays real historical days (data ends 30 June 2023). Live forecasting would need a daily job that fetches the latest PM2.5 and weather, then runs steps 2–3 on them before calling the model.
- The model uses today's observed weather, not tomorrow's weather forecast. Archived weather forecasts could not be downloaded, as noted in the report.
- The `--download-weather` option was carried over from the data-acquisition notebook but was not run here (the API was unreachable from the build environment). The default run uses the weather file already in `data/raw/`.
- The 80% range comes from separate quantile models. In rare cases it is widened slightly so that it always contains the forecast.
