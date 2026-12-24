"""Settings shared by every pipeline step: paths, stations, dates, feature lists and thresholds.

All values match the final-stage notebooks (1 - Leak-free Data Preparation, 2 - Final Forecasting
Experiments, 3 - High-Pollution Day Classification), so the pipeline reproduces their numbers.
"""
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

RAW_PM25_FILES = {
    2020: "aqpm2.5bangkokmetropolitanregion2563.csv",   # 2563 = 2020 in the Thai calendar
    2021: "pm2.52021.csv",
    2022: "pm2.52022.csv",
    2023: "pm2.52023.csv",                              # Jan-Jun 2023 only
}
RAW_WEATHER_FILE = "weather_daily_open_meteo_2020_2023.csv"

PANEL_FILE = PROCESSED_DIR / "pm25_weather_daily_clean.csv"      # step 2 output
FEATURES_FILE = PROCESSED_DIR / "pm25_features.csv"              # step 3 output
DISTANCES_FILE = PROCESSED_DIR / "station_distances_km.csv"

# ---------------------------------------------------------------- stations
STATIONS = ["02T", "03T", "05T", "10T", "11T", "12T", "50T", "52T", "53T", "54T", "59T", "61T"]
STATION_INFO = pd.DataFrame({
    "station_id": STATIONS,
    "station_name": ["Bansomdejchaopraya Rajabhat University", "Kanchanaphisek Road / Ratburana Post Office",
                     "Thai Meteorological Department Bangna", "National Housing Authority Khlong Chan",
                     "National Housing Authority Huai Khwang", "Nonsi Witthaya School", "Chulalongkorn Hospital",
                     "EGAT Thonburi", "Chokchai Police Station", "National Housing Authority Din Daeng",
                     "Government Public Relations Department", "Bodindecha Sing Singhaseni School"],
    "latitude": [13.7328, 13.6365, 13.6662, 13.7799, 13.7755, 13.7081, 13.7299, 13.7276, 13.7954, 13.7925, 13.7832, 13.7697],
    "longitude": [100.4877, 100.4143, 100.6057, 100.6460, 100.5692, 100.5473, 100.5365, 100.4866, 100.5930, 100.5502, 100.5405, 100.6146],
})

# ---------------------------------------------------------------- study period and splits (never shuffled)
FIRST_DAY, LAST_DAY = pd.Timestamp("2020-01-01"), pd.Timestamp("2023-06-30")
FIRST_FEATURE_DAY = pd.Timestamp("2020-01-08")     # 7-day history is complete from here
TRAIN_END = pd.Timestamp("2021-12-31")             # train: forecasts issued 8 Jan 2020 - 31 Dec 2021
VAL_START, VAL_END = pd.Timestamp("2022-01-01"), pd.Timestamp("2022-06-30")   # validation: same months as the test
FIT_END = pd.Timestamp("2022-12-31")               # final models are refit on everything up to here
# test: forecasts issued 1 Jan - 29 Jun 2023

SEED = 42
THRESHOLD = 37.5          # Thailand's 24-hour PM2.5 standard, µg/m³
INTERVAL_LEVEL = 0.80     # prediction interval coverage target
PUBLIC_HEALTH_RECALL = 0.90

# ---------------------------------------------------------------- feature groups
OWN = ["pm25_lag0", "pm25_lag1", "pm25_lag2", "pm25_lag7", "pm25_roll_mean_3", "pm25_roll_mean_7", "pm25_roll_std_7"]
TIME = ["month_sin", "month_cos", "doy_sin", "doy_cos", "is_dry_season"]
WX = ["temperature_2m", "relative_humidity_2m", "dew_point_2m", "surface_pressure", "precipitation", "cloud_cover",
      "wind_speed_10m", "wind_gusts_10m", "wind_speed_100m", "u10", "v10", "u100", "v100",
      "shortwave_radiation", "vapour_pressure_deficit", "boundary_layer_height"]
STN_TREE = ["station_code"]
STN_LIN = [f"station_{s}" for s in sorted(STATIONS)]
SPATIAL = ["neighbor_pm25_mean", "upwind_pm25_mean", "has_upwind_neighbor", "nbr_idw_pm25", "nearest_pm25",
           "upwind_soft_pm25", "nbr_mean_lag1", "nbr_mean_roll3", "nbr_mean_roll7"]

LIN_CORE = OWN + TIME + WX + STN_LIN       # sensor working, linear models (one-hot stations)
TREE_CORE = OWN + TIME + WX + STN_TREE     # sensor working, tree models
OUT_BASE = TIME + WX + STN_TREE            # sensor down: no own PM2.5
OUTAGE_COLS = OUT_BASE + SPATIAL           # sensor down + neighbours
