"""Step 4 - Model selection and training.

Every choice is made on the validation months (Jan-Jun 2022, the same season as the test) using models
trained on 2020-2021. The chosen models are then refit on 2020-2022 and saved. The test period
(Jan-Jun 2023) is not touched here; step 5 scores it once.

Saved to models/:
  forecaster.joblib          next-day PM2.5 (sensor working)
  outage_forecaster.joblib   next-day PM2.5 from weather + neighbours only (sensor down, alternative to the virtual sensor)
  interval_models.joblib     10th/90th-percentile models + conformal widening, for 80% prediction intervals
  warning_classifier.joblib  will tomorrow exceed 37.5? (sensor working), with two thresholds
  outage_classifier.joblib   same question, sensor down (weather + neighbours)
  model_card.json            what was chosen, on what data, and the validation scores
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score

from . import config as C
from .models import (choose_thresholds, classifier_candidates, fit, fit_classifier, load_features, load_panel,
                     predict, quantile_model, regression_candidates, splits, virtual_sensor_rows)


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def select_forecaster(df, S):
    val = df[S["val"]]
    log = []
    for fam, setting, make, cols, tgt in regression_candidates():
        est = fit(make(), df, S["train"], cols, tgt)
        log.append({"family": fam, "setting": setting, "make": make, "cols": cols, "target": tgt,
                    "val_MAE": mae(val["pm25_target"], predict(est, val, cols, tgt))})
    log = pd.DataFrame(log)
    best_per_family = log.loc[log.groupby("family")["val_MAE"].idxmin()].set_index("family")
    return log, best_per_family


def run():
    print("STEP 4 - Model selection and training")
    t0 = time.time()
    df, panel = load_features(), load_panel()
    S = splits(df)
    val = df[S["val"]]
    y_val, y_val_high = val["pm25_target"].values, (val["pm25_target"] > C.THRESHOLD).values
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    card = {"trained_on": f"{df.loc[S['trainval'], 'Date'].min().date()} to {C.FIT_END.date()}",
            "selected_on": f"{C.VAL_START.date()} to {C.VAL_END.date()} (models trained on data up to {C.TRAIN_END.date()})",
            "sklearn_version": sklearn.__version__}

    # ---- 1. Forecaster: model ladder, best family by validation MAE
    log, best = select_forecaster(df, S)
    log.drop(columns=["make", "cols"]).to_csv(C.REPORTS_DIR / "model_selection_regression.csv", index=False, float_format="%.4f")
    fam = best["val_MAE"].idxmin()
    row = best.loc[fam]
    persistence_val = mae(y_val, val["pm25_lag0"])
    print(f"  Forecaster: {len(log)} settings tried. Chosen: {fam} ({row['setting']}), validation MAE {row['val_MAE']:.2f} "
          f"vs persistence {persistence_val:.2f}")
    forecaster = fit(row["make"](), df, S["trainval"], row["cols"], row["target"])
    joblib.dump({"model": forecaster, "cols": row["cols"], "target": row["target"], "family": fam, "setting": row["setting"]},
                C.MODELS_DIR / "forecaster.joblib", compress=3)
    card["forecaster"] = {"family": fam, "setting": row["setting"], "target": row["target"], "n_features": len(row["cols"]),
                          "val_MAE": row["val_MAE"], "val_MAE_persistence": persistence_val,
                          "val_MAE_best_per_family": best["val_MAE"].round(4).to_dict()}

    # ---- 2. Sensor down: virtual sensor vs a neighbour-only model, chosen on validation
    out_fam = fam if fam in ("Random Forest", "Gradient Boosting") else "Random Forest"   # needs a tree model
    out_row = best.loc[out_fam]
    est_tr = fit(row["make"](), df, S["train"], row["cols"], row["target"])
    p_virtual = predict(est_tr, virtual_sensor_rows(val, panel, C.VAL_START), row["cols"], row["target"])
    p_nbr = predict(fit(out_row["make"](), df, S["train"], C.OUTAGE_COLS, "level"), val, C.OUTAGE_COLS, "level")
    p_none = predict(fit(out_row["make"](), df, S["train"], C.OUT_BASE, "level"), val, C.OUT_BASE, "level")
    outage_val = {"virtual_sensor": mae(y_val, p_virtual), "neighbour_only_model": mae(y_val, p_nbr), "no_neighbours": mae(y_val, p_none)}
    outage_method = min(["virtual_sensor", "neighbour_only_model"], key=outage_val.get)
    print(f"  Sensor down (validation MAE): virtual sensor {outage_val['virtual_sensor']:.2f}, neighbour-only model "
          f"{outage_val['neighbour_only_model']:.2f}, no neighbours {outage_val['no_neighbours']:.2f} -> {outage_method}")
    outage_model = fit(out_row["make"](), df, S["trainval"], C.OUTAGE_COLS, "level")
    joblib.dump({"model": outage_model, "cols": C.OUTAGE_COLS, "target": "level", "family": out_fam, "setting": out_row["setting"]},
                C.MODELS_DIR / "outage_forecaster.joblib", compress=3)
    card["sensor_down"] = {"method": outage_method, "val_MAE": outage_val, "neighbour_only_model": f"{out_fam} ({out_row['setting']})"}

    # ---- 3. 80% prediction intervals: quantile models trained on 2020-2021, conformal widening on validation
    intervals = {}
    for name, cols, tgt in [("sensor_working", C.TREE_CORE, "change"), ("sensor_down", C.OUTAGE_COLS, "level")]:
        lo_m = fit(quantile_model(0.10), df, S["train"], cols, tgt)
        hi_m = fit(quantile_model(0.90), df, S["train"], cols, tgt)
        a, b = predict(lo_m, val, cols, tgt), predict(hi_m, val, cols, tgt)
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        w = np.maximum(hi - lo, 1.0)
        E = np.maximum(lo - y_val, y_val - hi) / w
        qhat = float(np.quantile(E, min(1.0, np.ceil((len(E) + 1) * C.INTERVAL_LEVEL) / len(E))))
        intervals[name] = {"lo": lo_m, "hi": hi_m, "cols": cols, "target": tgt, "qhat": qhat}
    joblib.dump(intervals, C.MODELS_DIR / "interval_models.joblib", compress=3)
    card["intervals"] = {k: {"conformal_widening": v["qhat"]} for k, v in intervals.items()}
    print(f"  Prediction intervals calibrated to {C.INTERVAL_LEVEL:.0%} on validation")

    # ---- 4. Warning classifier: best family by validation PR-AUC, thresholds chosen on validation
    clog = []
    for cfam, setting, make, cols in classifier_candidates():
        p = fit_classifier(make(), df, S["train"], cols).predict_proba(val[cols])[:, 1]
        clog.append({"family": cfam, "setting": setting, "make": make, "cols": cols, "val_PR_AUC": average_precision_score(y_val_high, p)})
    clog = pd.DataFrame(clog)
    clog.drop(columns=["make", "cols"]).to_csv(C.REPORTS_DIR / "model_selection_classifier.csv", index=False, float_format="%.4f")
    cbest = clog.loc[clog.groupby("family")["val_PR_AUC"].idxmax()].set_index("family")
    cfam = cbest["val_PR_AUC"].idxmax()
    crow = cbest.loc[cfam]
    p_val = fit_classifier(crow["make"](), df, S["train"], crow["cols"]).predict_proba(val[crow["cols"]])[:, 1]
    th_bal, th_ph = choose_thresholds(y_val_high, p_val)
    clf = fit_classifier(crow["make"](), df, S["trainval"], crow["cols"])
    joblib.dump({"model": clf, "cols": crow["cols"], "family": cfam, "setting": crow["setting"],
                 "threshold_balanced": th_bal, "threshold_public_health": th_ph}, C.MODELS_DIR / "warning_classifier.joblib", compress=3)
    print(f"  Warning classifier: {cfam} ({crow['setting']}), validation PR-AUC {crow['val_PR_AUC']:.3f}; "
          f"thresholds balanced {th_bal:.3f}, public-health {th_ph:.3f}")
    card["warning_classifier"] = {"family": cfam, "setting": crow["setting"], "val_PR_AUC": crow["val_PR_AUC"],
                                  "threshold_balanced": th_bal, "threshold_public_health": th_ph}

    # ---- 5. Warning classifier for a broken sensor (weather + neighbours; tree model, as in notebook 3)
    ofam = "Random Forest" if cfam == "Logistic regression" else cfam
    orow = cbest.loc[ofam]
    p_val_o = fit_classifier(orow["make"](), df, S["train"], C.OUTAGE_COLS).predict_proba(val[C.OUTAGE_COLS])[:, 1]
    oth_bal, oth_ph = choose_thresholds(y_val_high, p_val_o)
    oclf = fit_classifier(orow["make"](), df, S["trainval"], C.OUTAGE_COLS)
    joblib.dump({"model": oclf, "cols": C.OUTAGE_COLS, "family": ofam, "setting": orow["setting"],
                 "threshold_balanced": oth_bal, "threshold_public_health": oth_ph}, C.MODELS_DIR / "outage_classifier.joblib", compress=3)
    card["outage_classifier"] = {"family": ofam, "setting": orow["setting"], "threshold_balanced": oth_bal, "threshold_public_health": oth_ph}

    with open(C.MODELS_DIR / "model_card.json", "w") as f:
        json.dump(card, f, indent=2, default=float)
    print(f"  Saved 5 models + model_card.json to models/ ({time.time() - t0:.0f}s)")
    return card
