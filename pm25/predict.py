"""Step 6 - Inference: the interface a web app or API calls.

    from pm25.predict import Forecaster
    fc = Forecaster()                                    # loads the saved models once
    fc.forecast("05T", "2023-02-10")                     # one station, sensor working
    fc.forecast("05T", "2023-02-10", sensor_down=True)   # pretend its sensor is broken
    fc.forecast_city("2023-02-10")                       # all 12 stations, as a table

Command line:
    python -m pm25.predict --station 05T --date 2023-02-10 [--sensor-down]

`date` is the day the forecast is issued (day t, the latest data); the forecast is for the next day.
Available dates: 8 Jan 2020 - 30 Jun 2023 (the processed data). Dates in 2020-2022 were seen during
training, so for an honest demo use dates in 2023.
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .models import load_features, load_panel, predict, virtual_sensor_rows

OUTAGE_DAYS = 7   # in sensor-down mode the sensor is treated as broken for the last 7 days, so no own reading is used


class Forecaster:
    def __init__(self):
        self.F = joblib.load(C.MODELS_DIR / "forecaster.joblib")
        self.O = joblib.load(C.MODELS_DIR / "outage_forecaster.joblib")
        self.Q = joblib.load(C.MODELS_DIR / "interval_models.joblib")
        self.W = joblib.load(C.MODELS_DIR / "warning_classifier.joblib")
        self.WO = joblib.load(C.MODELS_DIR / "outage_classifier.joblib")
        with open(C.MODELS_DIR / "model_card.json") as f:
            self.card = json.load(f)
        self.features, self.panel = load_features(), load_panel()
        self.stations = C.STATION_INFO.set_index("station_id")

    @property
    def date_range(self):
        return self.features["Date"].min().date(), self.features["Date"].max().date()

    def _rows(self, date, station=None):
        date = pd.Timestamp(date)
        rows = self.features[self.features["Date"] == date]
        if station is not None:
            rows = rows[rows["station_id"] == station]
        if rows.empty:
            lo, hi = self.date_range
            raise ValueError(f"No data for station={station} on {date.date()}. Stations: {C.STATIONS}; dates {lo} to {hi}.")
        return rows

    def _interval(self, rows, name):
        q = self.Q[name]
        a, b = predict(q["lo"], rows, q["cols"], q["target"]), predict(q["hi"], rows, q["cols"], q["target"])
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        w = np.maximum(hi - lo, 1.0)
        return np.clip(lo - q["qhat"] * w, 0, None), hi + q["qhat"] * w

    def _predict_rows(self, rows, sensor_down=False):
        date = rows["Date"].iloc[0]
        if not sensor_down:
            point = predict(self.F["model"], rows, self.F["cols"], self.F["target"])
            lo, hi = self._interval(rows, "sensor_working")
            W, method = self.W, f"{self.F['family']} on the station's own readings, weather and calendar"
        else:
            if self.card["sensor_down"]["method"] == "virtual_sensor":
                virt = virtual_sensor_rows(rows, self.panel, date - pd.Timedelta(days=OUTAGE_DAYS - 1))
                point = predict(self.F["model"], virt, self.F["cols"], self.F["target"])
                method = "virtual sensor: readings rebuilt from neighbouring stations, then the normal model"
            else:
                point = predict(self.O["model"], rows, self.O["cols"], "level")
                method = "neighbour-only model (weather + neighbouring stations)"
            lo, hi = self._interval(rows, "sensor_down")
            W = self.WO
        # The interval comes from separate quantile models; widen it if needed so it always contains the forecast.
        lo, hi = np.minimum(lo, point), np.maximum(hi, point)
        prob = W["model"].predict_proba(rows[W["cols"]])[:, 1]
        return point, lo, hi, prob, W, method

    def _result(self, row, point, lo, hi, prob, W, method, sensor_down):
        if prob > W["threshold_balanced"]:
            level = "WARNING: high-pollution day likely"
        elif prob > W["threshold_public_health"]:
            level = "CAUTION: possible high-pollution day"
        else:
            level = "No warning"
        actual = row["pm25_target"]
        return {
            "station_id": row["station_id"], "station_name": self.stations.loc[row["station_id"], "station_name"],
            "issued_on": str(row["Date"].date()), "forecast_for": str((row["Date"] + pd.Timedelta(days=1)).date()),
            "sensor_down": sensor_down, "method": method,
            "pm25_today": None if sensor_down else round(float(row["pm25_lag0"]), 1),
            "today_was_measured": bool(row["today_measured"]),
            "forecast_pm25": round(float(point), 1),
            "interval_80pct": [round(float(lo), 1), round(float(hi), 1)],
            "above_standard_37.5": bool(point > C.THRESHOLD),
            "warning_probability": round(float(prob), 3),
            "warning": level,
            "actual_pm25_tomorrow": None if pd.isna(actual) else round(float(actual), 1),
            "seen_in_training": bool(row["Date"] <= C.FIT_END),
        }

    def forecast(self, station, date, sensor_down=False):
        rows = self._rows(date, station)
        point, lo, hi, prob, W, method = self._predict_rows(rows, sensor_down)
        return self._result(rows.iloc[0], point[0], lo[0], hi[0], prob[0], W, method, sensor_down)

    def forecast_city(self, date, sensor_down=False):
        rows = self._rows(date)
        point, lo, hi, prob, W, method = self._predict_rows(rows, sensor_down)
        return pd.DataFrame([self._result(r, point[i], lo[i], hi[i], prob[i], W, method, sensor_down)
                             for i, (_, r) in enumerate(rows.iterrows())])


def main():
    ap = argparse.ArgumentParser(description="Next-day PM2.5 forecast for a Bangkok station")
    ap.add_argument("--station", default=None, help="station id, e.g. 05T (omit for all 12 stations)")
    ap.add_argument("--date", required=True, help="day the forecast is issued, YYYY-MM-DD")
    ap.add_argument("--sensor-down", action="store_true", help="pretend the station's own sensor is broken")
    a = ap.parse_args()
    fc = Forecaster()
    if a.station:
        print(json.dumps(fc.forecast(a.station, a.date, a.sensor_down), indent=2, ensure_ascii=False))
    else:
        cols = ["station_id", "forecast_pm25", "interval_80pct", "warning_probability", "warning", "actual_pm25_tomorrow"]
        print(fc.forecast_city(a.date, a.sensor_down)[cols].to_string(index=False))


if __name__ == "__main__":
    main()
