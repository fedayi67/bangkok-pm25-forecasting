"""Checks on the saved models: they load, forecast sensibly and refuse nothing they should accept."""
import json
from pathlib import Path

import pytest

from pm25.predict import Forecaster

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def fc():
    return Forecaster()


def test_known_forecast(fc):
    r = fc.forecast("05T", "2023-02-10")
    assert r["forecast_pm25"] == pytest.approx(17.9, abs=0.2)
    assert r["seen_in_training"] is False


def test_sensor_down_ignores_own_reading(fc):
    r = fc.forecast("05T", "2023-02-10", sensor_down=True)
    assert r["pm25_today"] is None
    assert r["forecast_pm25"] == pytest.approx(19.1, abs=0.2)


@pytest.mark.parametrize("down", [False, True])
def test_range_contains_forecast(fc, down):
    r = fc.forecast("50T", "2023-03-01", sensor_down=down)
    low, high = r["interval_80pct"]
    assert low <= r["forecast_pm25"] <= high


def test_city_forecast_covers_all_stations(fc):
    assert len(fc.forecast_city("2023-02-10")) == 12


def test_reported_scores():
    m = json.loads((ROOT / "reports" / "test_metrics.json").read_text())["forecast"]
    assert m["chosen model: Lasso"]["MAE"] < m["persistence (tomorrow = today)"]["MAE"]
    assert m["sensor down: virtual sensor"]["MAE"] < m["sensor down: no neighbours"]["MAE"]
