"""Step 5 - Evaluation on the held-out test period (forecasts issued 1 Jan - 29 Jun 2023).

The saved models are scored once on the test period, next to the baselines, and the key numbers are
checked against the final-stage notebooks so the pipeline is known to reproduce them.
Outputs: reports/test_metrics.json, reports/test_predictions.csv
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from . import config as C
from .models import cls_scores, fit, load_features, load_panel, predict, splits, virtual_sensor_rows

# Reference values from the saved notebook runs (Results/table1, table5, table8, tableC1, tableC2)
NOTEBOOK = {
    "forecast: chosen model MAE": 5.549, "forecast: persistence MAE": 5.777,
    "sensor down: virtual sensor MAE": 6.160, "sensor down: neighbour-only model MAE": 6.750,
    "sensor down: no neighbours MAE": 9.472,
    "interval coverage, sensor working": 0.798, "interval coverage, sensor down": 0.728,
    "warning: classifier F1 (balanced)": 0.798, "warning: classifier recall (public-health)": 0.911,
    "warning: sensor down + neighbours F1 (balanced)": 0.770,
}


def regression_scores(y, p, episode):
    y, p, ep = np.asarray(y, float), np.asarray(p, float), np.asarray(episode, bool)
    e = y - p
    return {"MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2))),
            "R2": float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)),
            "MAE_severe_episode_days": float(np.mean(np.abs(e[ep]))),
            "hit_rate_above_37.5": float(((y > C.THRESHOLD) & (p > C.THRESHOLD)).sum() / max((y > C.THRESHOLD).sum(), 1)),
            "false_alarm_ratio": float(((p > C.THRESHOLD) & (y <= C.THRESHOLD)).sum() / max((p > C.THRESHOLD).sum(), 1))}


def climatology(rows, panel, last_day):
    hist = panel[(panel["Date"] <= last_day) & panel["pm25_obs"].notna()].copy()
    hist["md"], hist["m"] = hist["Date"].dt.strftime("%m-%d"), hist["Date"].dt.month
    by_day, by_month = hist.groupby(["station_id", "md"])["pm25_obs"].mean(), hist.groupby(["station_id", "m"])["pm25_obs"].mean()
    nxt = rows["Date"] + pd.Timedelta(days=1)
    p = by_day.reindex(list(zip(rows["station_id"], nxt.dt.strftime("%m-%d")))).values
    p = np.where(np.isnan(p), by_month.reindex(list(zip(rows["station_id"], nxt.dt.month))).values, p)
    return np.where(np.isnan(p), hist.groupby("station_id")["pm25_obs"].mean().reindex(rows["station_id"]).values, p)


def run():
    print("STEP 5 - Evaluation on the test period (Jan-Jun 2023)")
    df, panel = load_features(), load_panel()
    S = splits(df)
    test = df[S["test"]].copy()
    y = test["pm25_target"].values
    y_high = y > C.THRESHOLD
    city_next = df[df["target_measured"]].groupby("Date")["pm25_target"].mean()
    episode_thr = city_next[city_next.index <= C.FIT_END].quantile(0.90)
    ep = test["Date"].map(city_next).values >= episode_thr

    F = joblib.load(C.MODELS_DIR / "forecaster.joblib")
    O = joblib.load(C.MODELS_DIR / "outage_forecaster.joblib")
    Q = joblib.load(C.MODELS_DIR / "interval_models.joblib")
    W = joblib.load(C.MODELS_DIR / "warning_classifier.joblib")
    WO = joblib.load(C.MODELS_DIR / "outage_classifier.joblib")

    # ---- forecasts
    P = {"persistence (tomorrow = today)": test["pm25_lag0"].values,
         "climatology (usual level for the date)": climatology(test, panel, C.FIT_END),
         f"chosen model: {F['family']}": predict(F["model"], test, F["cols"], F["target"])}
    no_nbr = fit(type(O["model"])(**O["model"].get_params()), df, S["trainval"], C.OUT_BASE, "level")
    P["sensor down: no neighbours"] = predict(no_nbr, test, C.OUT_BASE, "level")
    P["sensor down: neighbour-only model"] = predict(O["model"], test, O["cols"], "level")
    P["sensor down: virtual sensor"] = predict(F["model"], virtual_sensor_rows(test, panel, test["Date"].min()), F["cols"], F["target"])
    forecast = {k: regression_scores(y, p, ep) for k, p in P.items()}
    working, down = forecast[f"chosen model: {F['family']}"]["MAE"], forecast["sensor down: no neighbours"]["MAE"]
    recovered = 100 * (down - forecast["sensor down: virtual sensor"]["MAE"]) / (down - working)

    # ---- intervals
    cover = {}
    for name in ["sensor_working", "sensor_down"]:
        q = Q[name]
        a, b = predict(q["lo"], test, q["cols"], q["target"]), predict(q["hi"], test, q["cols"], q["target"])
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        w = np.maximum(hi - lo, 1.0)
        lo, hi = np.clip(lo - q["qhat"] * w, 0, None), hi + q["qhat"] * w
        inside = (y >= lo) & (y <= hi)
        cover[name] = {"coverage_all_days": float(inside.mean()), "coverage_severe_days": float(inside[ep].mean()),
                       "mean_width": float((hi - lo).mean())}

    # ---- warnings
    prob = W["model"].predict_proba(test[W["cols"]])[:, 1]
    oprob = WO["model"].predict_proba(test[WO["cols"]])[:, 1]
    warn = {"persistence: today > 37.5": cls_scores(y_high, test["pm25_lag0"].values > C.THRESHOLD),
            f"classifier ({W['family']}), balanced": cls_scores(y_high, prob > W["threshold_balanced"]),
            f"classifier ({W['family']}), public-health": cls_scores(y_high, prob > W["threshold_public_health"]),
            "sensor down + neighbours, balanced": cls_scores(y_high, oprob > WO["threshold_balanced"]),
            "sensor down + neighbours, public-health": cls_scores(y_high, oprob > WO["threshold_public_health"])}
    warn[f"classifier ({W['family']}), balanced"]["PR_AUC"] = float(average_precision_score(y_high, prob))

    metrics = {"test_period": f"{test['Date'].min().date()} to {test['Date'].max().date()}",
               "test_forecasts": int(len(test)), "share_above_37.5": float(y_high.mean()),
               "severe_episode_threshold": float(episode_thr), "forecast": forecast,
               "outage_accuracy_recovered_by_virtual_sensor_pct": float(recovered),
               "prediction_intervals_80pct": cover, "warnings": warn}

    # ---- reproduce the notebook numbers
    got = {"forecast: chosen model MAE": working, "forecast: persistence MAE": forecast["persistence (tomorrow = today)"]["MAE"],
           "sensor down: virtual sensor MAE": forecast["sensor down: virtual sensor"]["MAE"],
           "sensor down: neighbour-only model MAE": forecast["sensor down: neighbour-only model"]["MAE"],
           "sensor down: no neighbours MAE": down,
           "interval coverage, sensor working": cover["sensor_working"]["coverage_all_days"],
           "interval coverage, sensor down": cover["sensor_down"]["coverage_all_days"],
           "warning: classifier F1 (balanced)": warn[f"classifier ({W['family']}), balanced"]["F1"],
           "warning: classifier recall (public-health)": warn[f"classifier ({W['family']}), public-health"]["recall"],
           "warning: sensor down + neighbours F1 (balanced)": warn["sensor down + neighbours, balanced"]["F1"]}
    check = pd.DataFrame({"pipeline": got, "notebooks": NOTEBOOK})
    check["difference"] = check["pipeline"] - check["notebooks"]
    metrics["check_against_notebooks"] = check.round(4).to_dict(orient="index")

    with open(C.REPORTS_DIR / "test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    out = test[["Date", "station_id", "pm25_lag0", "pm25_target"]].rename(columns={"pm25_lag0": "pm25_today", "pm25_target": "pm25_tomorrow_actual"})
    for k, p in P.items():
        out[k] = np.round(p, 2)
    out["warning_probability"] = np.round(prob, 4)
    out.to_csv(C.REPORTS_DIR / "test_predictions.csv", index=False)

    print(pd.DataFrame(forecast).T[["MAE", "RMSE", "R2", "MAE_severe_episode_days"]].round(2).to_string())
    print(f"  Virtual sensor recovers {recovered:.0f}% of the accuracy lost to a six-month outage")
    print("\n  Same numbers as the notebooks?")
    print(check.round(3).to_string())
    return metrics
