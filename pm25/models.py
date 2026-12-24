"""Shared helpers: data splits, candidate models, fitting, and the virtual sensor."""
import numpy as np
import pandas as pd
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from . import config as C
from .features import own_history


# ---------------------------------------------------------------- data and splits
def load_features():
    df = pd.read_csv(C.FEATURES_FILE, parse_dates=["Date"])
    return df.sort_values(["station_id", "Date"]).reset_index(drop=True)


def load_panel():
    return pd.read_csv(C.PANEL_FILE, parse_dates=["Date"]).sort_values(["station_id", "Date"]).reset_index(drop=True)


def splits(df):
    """Chronological splits. Only rows whose next-day reading was measured are used."""
    use, d = df["target_measured"].values, df["Date"]
    return {"train": use & (d <= C.TRAIN_END).values,
            "val": use & ((d >= C.VAL_START) & (d <= C.VAL_END)).values,
            "trainval": use & (d <= C.FIT_END).values,
            "test": use & (d > C.FIT_END).values}


# ---------------------------------------------------------------- candidate models (same grids as notebooks 2 and 3)
def regression_candidates():
    c = []
    for a in [0.1, 1, 10, 100]:
        for tgt in ["level", "log"]:
            c.append(("Ridge", f"alpha={a}, target={tgt}", lambda a=a: make_pipeline(StandardScaler(), Ridge(alpha=a)), C.LIN_CORE, tgt))
    for a in [0.01, 0.05, 0.1, 0.5]:
        c.append(("Lasso", f"alpha={a}", lambda a=a: make_pipeline(StandardScaler(), Lasso(alpha=a, max_iter=20000)), C.LIN_CORE, "level"))
    for k in [10, 25, 50]:
        c.append(("KNN", f"k={k}", lambda k=k: make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=k)), C.LIN_CORE, "level"))
    for Cc in [3, 10, 30]:
        c.append(("SVR", f"C={Cc}", lambda Cc=Cc: make_pipeline(StandardScaler(), SVR(C=Cc, epsilon=1.0)), C.LIN_CORE, "level"))
    for leaf in [1, 5]:
        for mf in [0.5, 1.0]:
            for tgt in ["level", "change"]:
                c.append(("Random Forest", f"min_leaf={leaf}, max_features={mf}, target={tgt}",
                          lambda leaf=leaf, mf=mf: RandomForestRegressor(n_estimators=300, min_samples_leaf=leaf, max_features=mf,
                                                                         n_jobs=-1, random_state=C.SEED), C.TREE_CORE, tgt))
    for it in [300, 600]:
        for leaves in [15, 31]:
            for tgt in ["level", "change"]:
                c.append(("Gradient Boosting", f"trees={it}, leaves={leaves}, target={tgt}",
                          lambda it=it, leaves=leaves: HistGradientBoostingRegressor(
                              max_iter=it, learning_rate=0.05, max_leaf_nodes=leaves, min_samples_leaf=20,
                              l2_regularization=1.0, early_stopping=False, random_state=C.SEED), C.TREE_CORE, tgt))
    return c


def classifier_candidates():
    c = []
    for Cc in [0.01, 0.1, 1.0]:
        c.append(("Logistic regression", f"C={Cc}", lambda Cc=Cc: make_pipeline(
            StandardScaler(), LogisticRegression(C=Cc, class_weight="balanced", max_iter=5000)), C.LIN_CORE))
    for leaf in [5, 20]:
        for mf in [0.5, 1.0]:
            c.append(("Random Forest", f"min_leaf={leaf}, max_features={mf}", lambda leaf=leaf, mf=mf: RandomForestClassifier(
                n_estimators=400, min_samples_leaf=leaf, max_features=mf, class_weight="balanced_subsample",
                n_jobs=-1, random_state=C.SEED), C.TREE_CORE))
    for it in [200, 500]:
        for leaves in [15, 31]:
            c.append(("Gradient Boosting", f"trees={it}, leaves={leaves}", lambda it=it, leaves=leaves: HistGradientBoostingClassifier(
                max_iter=it, learning_rate=0.05, max_leaf_nodes=leaves, min_samples_leaf=20, l2_regularization=1.0,
                class_weight="balanced", early_stopping=False, random_state=C.SEED), C.TREE_CORE))
    return c


def quantile_model(q):
    return HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                         min_samples_leaf=20, early_stopping=False, random_state=C.SEED)


# ---------------------------------------------------------------- fitting and predicting
def fit(est, df, mask, cols, target="level"):
    """target: 'level' = PM2.5(t+1); 'log' = log1p of it; 'change' = PM2.5(t+1) - PM2.5(t)."""
    X, y = df.loc[mask, cols], df.loc[mask, "pm25_target"]
    if target == "log":
        y = np.log1p(y)
    elif target == "change":
        y = y - df.loc[mask, "pm25_lag0"]
    return est.fit(X, y)


def predict(est, X, cols, target="level"):
    p = est.predict(X[cols])
    if target == "change":
        p = p + X["pm25_lag0"].values
    elif target == "log":
        p = np.expm1(p)
    return np.clip(p, 0, None)


def fit_classifier(est, df, mask, cols):
    return est.fit(df.loc[mask, cols], (df.loc[mask, "pm25_target"] > C.THRESHOLD).astype(int))


# ---------------------------------------------------------------- virtual sensor
def virtual_sensor_rows(rows, panel, outage_start):
    """Pretend each station's sensor is down from `outage_start` on. Its daily readings are rebuilt as
    (its median ratio to the neighbours in the 30 days before the outage) x (the neighbours' measured mean
    that day). Returns `rows` with the own-PM2.5 features recomputed from these virtual readings, ready for
    the NORMAL forecasting model."""
    wide_in = panel.pivot(index="Date", columns="station_id", values="pm25_input")[C.STATIONS]
    wide_nbr = panel.pivot(index="Date", columns="station_id", values="nbr_mean_measured")[C.STATIONS]
    wide_ratio = panel.pivot(index="Date", columns="station_id", values="ratio_to_nbr_30d")[C.STATIONS]
    outage_start = pd.Timestamp(outage_start)
    virt = wide_in.copy()
    after = virt.index >= outage_start
    virt.loc[after] = wide_nbr.loc[after].values * wide_ratio.loc[outage_start].values
    virt = virt.ffill()                                     # a day when no neighbour reported
    series = virt.stack().rename("pm25_input").reset_index()
    return rows.drop(columns=C.OWN).merge(own_history(series), on=["station_id", "Date"], how="left")


# ---------------------------------------------------------------- warning metrics
def cls_scores(y_high, warn):
    y, w = np.asarray(y_high, bool), np.asarray(warn, bool)
    tp, fp, fn, tn = (y & w).sum(), (~y & w).sum(), (y & ~w).sum(), (~y & ~w).sum()
    rec = tp / max(tp + fn, 1)
    return {"recall": rec, "precision": tp / max(tp + fp, 1), "F1": 2 * tp / max(2 * tp + fp + fn, 1),
            "false_alarm_ratio": fp / max(tp + fp, 1), "balanced_accuracy": 0.5 * (rec + tn / max(tn + fp, 1)),
            "missed_polluted_days": int(fn), "false_alarms": int(fp), "warnings_issued": int(tp + fp)}


def choose_thresholds(y_high, prob):
    """Balanced = best F1; public-health = highest threshold that still catches >= 90% of polluted days."""
    grid = np.arange(0.02, 0.981, 0.005)
    f1 = np.array([cls_scores(y_high, prob > c)["F1"] for c in grid])
    rec = np.array([cls_scores(y_high, prob > c)["recall"] for c in grid])
    ok = np.where(rec >= C.PUBLIC_HEALTH_RECALL)[0]
    return float(grid[int(np.argmax(f1))]), float(grid[ok.max() if len(ok) else 0])
