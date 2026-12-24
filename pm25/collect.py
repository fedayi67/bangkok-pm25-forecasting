"""Step 1 - Data collection.

Sources
- PM2.5: daily station readings from the Pollution Control Department, published on data.go.th as one
  CSV per year (Thai TIS-620 encoding). These are downloaded by hand and kept in data/raw/.
- Weather: Open-Meteo historical archive (https://archive-api.open-meteo.com/v1/archive), hourly values at
  each station's coordinates, reduced to 00/06/12/18 h and then to daily values (mean; sum for rain;
  wind direction from the averaged u/v components). This is the same procedure as
  "Data Acquire for Project.ipynb". The result is kept in data/raw/ so the pipeline runs offline.

By default this step only checks that the raw files are present and readable. Run
    python run_pipeline.py --download-weather
to rebuild the weather file from the Open-Meteo API (needs internet; the API rate-limits, so it retries).
"""
import time

import numpy as np
import pandas as pd

from . import config as C

WEATHER_API = "https://archive-api.open-meteo.com/v1/archive"
HOURLY_VARS = ["temperature_2m", "relative_humidity_2m", "dew_point_2m", "apparent_temperature", "surface_pressure",
               "precipitation", "rain", "cloud_cover", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high",
               "wind_speed_10m", "wind_direction_10m", "wind_gusts_10m", "wind_speed_100m", "wind_direction_100m",
               "shortwave_radiation", "vapour_pressure_deficit", "boundary_layer_height"]


def _uv(speed, direction_deg):
    rad = np.deg2rad(direction_deg)
    return -speed * np.sin(rad), -speed * np.cos(rad)


def download_weather(start=C.FIRST_DAY, end=C.LAST_DAY, retries=5):
    """Download hourly weather for the 12 stations and aggregate it to daily values."""
    import requests

    frames = []
    for _, st in C.STATION_INFO.iterrows():
        params = {"latitude": st["latitude"], "longitude": st["longitude"],
                  "start_date": start.strftime("%Y-%m-%d"), "end_date": end.strftime("%Y-%m-%d"),
                  "hourly": ",".join(HOURLY_VARS), "timezone": "Asia/Bangkok", "wind_speed_unit": "ms",
                  "temperature_unit": "celsius", "precipitation_unit": "mm"}
        for attempt in range(retries):
            try:
                r = requests.get(WEATHER_API, params=params, timeout=60)
                r.raise_for_status()
                h = pd.DataFrame(r.json()["hourly"])
                break
            except Exception as e:                                  # rate limit (429) or network error
                wait = 30 * 2 ** attempt
                print(f"  {st['station_id']}: {e} - retrying in {wait}s")
                time.sleep(wait)
        else:
            raise RuntimeError(f"Weather download failed for {st['station_id']}")
        h["time"] = pd.to_datetime(h["time"])
        h = h[h["time"].dt.hour.isin([0, 6, 12, 18])].copy()        # 6-hourly, as in the original notebook
        h["station_id"] = st["station_id"]
        frames.append(h)
        print(f"  {st['station_id']}: {len(h)} six-hourly rows")
        time.sleep(15)

    w = pd.concat(frames, ignore_index=True)
    w["u10"], w["v10"] = _uv(w["wind_speed_10m"], w["wind_direction_10m"])
    w["u100"], w["v100"] = _uv(w["wind_speed_100m"], w["wind_direction_100m"])
    w["Date"] = w["time"].dt.normalize()
    mean_cols = [c for c in HOURLY_VARS + ["u10", "v10", "u100", "v100"]
                 if c not in ("precipitation", "rain", "wind_direction_10m", "wind_direction_100m")]
    agg = {c: "mean" for c in mean_cols} | {"precipitation": "sum", "rain": "sum"}
    daily = w.groupby(["Date", "station_id"], as_index=False).agg(agg)
    daily["wind_direction_10m"] = np.degrees(np.arctan2(-daily["u10"], -daily["v10"])) % 360
    daily["wind_direction_100m"] = np.degrees(np.arctan2(-daily["u100"], -daily["v100"])) % 360
    meta = C.STATION_INFO.rename(columns={"latitude": "station_latitude", "longitude": "station_longitude"})
    daily = daily.merge(meta, on="station_id", how="left")
    out = C.RAW_DIR / C.RAW_WEATHER_FILE
    daily.to_csv(out, index=False)
    print(f"Saved {out.name}: {daily.shape}")


def run(download=False):
    print("STEP 1 - Data collection")
    if download:
        download_weather()
    missing = [f for f in list(C.RAW_PM25_FILES.values()) + [C.RAW_WEATHER_FILE] if not (C.RAW_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing raw files in {C.RAW_DIR}: {missing}")
    for year, f in C.RAW_PM25_FILES.items():
        raw = pd.read_csv(C.RAW_DIR / f, encoding="tis-620")
        absent = [s for s in C.STATIONS if s not in raw.columns]
        assert not absent, f"{f}: stations missing {absent}"
        print(f"  PM2.5 {year}: {f} ({len(raw)} rows)")
    wx = pd.read_csv(C.RAW_DIR / C.RAW_WEATHER_FILE, usecols=["Date", "station_id"])
    print(f"  Weather: {C.RAW_WEATHER_FILE} ({len(wx):,} station-days, {wx['Date'].min()} to {wx['Date'].max()})")
