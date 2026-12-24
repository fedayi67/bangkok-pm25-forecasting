"""Step 3 - Feature engineering, target and leakage checks (notebook 1, sections 5-6).

Every feature uses information up to the end of day t only. The target is the MEASURED PM2.5 of day t+1;
rows whose next-day reading is missing keep an empty target and are never used for training or scoring.
(The oracle "actual tomorrow's weather" features of the notebooks are left out: they are an upper bound
for research, not something a deployed model can know.)
"""
import numpy as np
import pandas as pd

from . import config as C
from .preprocess import neighbour_mean


def own_history(frame, col="pm25_input"):
    """Own PM2.5 history features from a daily series (also used to simulate a broken sensor)."""
    f = frame[["station_id", "Date", col]].copy().sort_values(["station_id", "Date"])
    g = f.groupby("station_id")[col]
    f["pm25_lag0"] = f[col]
    f["pm25_lag1"], f["pm25_lag2"], f["pm25_lag7"] = g.shift(1), g.shift(2), g.shift(7)
    f["pm25_roll_mean_3"] = g.transform(lambda s: s.rolling(3, min_periods=3).mean())
    f["pm25_roll_mean_7"] = g.transform(lambda s: s.rolling(7, min_periods=7).mean())
    f["pm25_roll_std_7"] = g.transform(lambda s: s.rolling(7, min_periods=7).std())
    return f.drop(columns=col)


def station_geometry():
    meta = C.STATION_INFO.set_index("station_id").loc[C.STATIONS]
    lat, lon = np.radians(meta["latitude"].values), np.radians(meta["longitude"].values)
    a = np.sin((lat[:, None] - lat) / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon[:, None] - lon) / 2) ** 2
    dist = pd.DataFrame(2 * 6371 * np.arcsin(np.sqrt(a)), index=C.STATIONS, columns=C.STATIONS)
    x = np.sin(lon[None, :] - lon[:, None]) * np.cos(lat[None, :])
    y = np.cos(lat[:, None]) * np.sin(lat[None, :]) - np.sin(lat[:, None]) * np.cos(lat[None, :]) * np.cos(lon[None, :] - lon[:, None])
    bearing = pd.DataFrame((np.degrees(np.arctan2(x, y)) + 360) % 360, index=C.STATIONS, columns=C.STATIONS)
    return dist, bearing


def _wmean(vals, w):
    ok = ~np.isnan(vals)
    ww = np.where(ok, w, 0.0)
    den = ww.sum(axis=1)
    return np.where(den > 0, np.nansum(np.where(ok, vals, 0.0) * ww, axis=1) / np.where(den > 0, den, 1), np.nan)


def neighbour_features(panel):
    """Neighbour features from the other stations' MEASURED readings only (never filled values)."""
    wide = panel.pivot(index="Date", columns="station_id", values="pm25_obs")[C.STATIONS]
    wdir = panel.pivot(index="Date", columns="station_id", values="wind_direction_10m")[C.STATIONS]
    nbr = neighbour_mean(wide)
    dist, bearing = station_geometry()
    feats = []
    for a in C.STATIONS:
        others = [b for b in C.STATIONS if b != a]
        d = dist.loc[a, others].values
        vals = wide[others].values
        idw = _wmean(vals, np.broadcast_to(1 / d, vals.shape))
        ang = (wdir[a].values[:, None] - bearing.loc[a, others].values[None, :] + 180) % 360 - 180
        hard = _wmean(vals, (np.abs(ang) <= 45).astype(float))                     # within 45° of upwind
        soft = _wmean(vals, np.clip(np.cos(np.radians(ang)), 0, None) / d[None, :])
        nearest = pd.DataFrame(vals[:, np.argsort(d)]).bfill(axis=1).iloc[:, 0].values
        feats.append(pd.DataFrame({
            "Date": wide.index, "station_id": a,
            "neighbor_pm25_mean": nbr[a].values,
            "upwind_pm25_mean": np.where(np.isnan(hard), nbr[a].values, hard),
            "has_upwind_neighbor": (~np.isnan(hard)).astype(int),
            "nbr_idw_pm25": idw, "nearest_pm25": nearest,
            "upwind_soft_pm25": np.where(np.isnan(soft), idw, soft),
            "nbr_mean_lag1": nbr[a].shift(1).values,
            "nbr_mean_roll3": nbr[a].rolling(3, min_periods=1).mean().values,
            "nbr_mean_roll7": nbr[a].rolling(7, min_periods=1).mean().values,
            "nearest_km": d.min(),
        }))
    out = pd.concat(feats).sort_values(["station_id", "Date"])
    out[C.SPATIAL] = out.groupby("station_id")[C.SPATIAL].ffill()     # days when no other station reported
    return out, dist


def build_features(panel):
    df = panel.sort_values(["station_id", "Date"]).reset_index(drop=True)
    df = df.merge(own_history(df), on=["station_id", "Date"], how="left")
    df["today_measured"] = df["pm25_obs"].notna()

    df["month"], df["day_of_year"] = df["Date"].dt.month, df["Date"].dt.dayofyear
    df["is_dry_season"] = df["month"].isin([11, 12, 1, 2, 3, 4]).astype(int)
    df["month_sin"], df["month_cos"] = np.sin(2 * np.pi * df["month"] / 12), np.cos(2 * np.pi * df["month"] / 12)
    df["doy_sin"], df["doy_cos"] = np.sin(2 * np.pi * df["day_of_year"] / 365.25), np.cos(2 * np.pi * df["day_of_year"] / 365.25)

    df["station_code"] = df["station_id"].map({s: i for i, s in enumerate(sorted(C.STATIONS))})
    for s in sorted(C.STATIONS):
        df[f"station_{s}"] = (df["station_id"] == s).astype(int)

    nbr, dist = neighbour_features(df)
    df = df.merge(nbr, on=["Date", "station_id"], how="left")

    df = df.sort_values(["station_id", "Date"]).reset_index(drop=True)
    df["pm25_target"] = df.groupby("station_id")["pm25_obs"].shift(-1)     # measured next-day value only
    df["target_measured"] = df["pm25_target"].notna()
    return df[df["Date"] >= C.FIRST_FEATURE_DAY].reset_index(drop=True), dist


def leakage_checks(features, panel):
    assert features[C.OWN + C.SPATIAL + C.WX].notna().all().all(), "inputs must be complete"
    # 1) the target is the measured reading of the NEXT calendar day at the same station
    lookup = panel.set_index(["station_id", "Date"])["pm25_obs"]
    nxt = lookup.reindex(list(zip(features["station_id"], features["Date"] + pd.Timedelta(days=1)))).values
    assert np.allclose(features["pm25_target"].values, nxt, equal_nan=True), "target is not tomorrow's measured value"
    # 2) "today" is the measured value whenever one exists; filled values only where the sensor was missing
    m = features["today_measured"]
    assert np.allclose(features.loc[m, "pm25_lag0"], features.loc[m, "pm25_obs"]), "a measured input was overwritten"
    # 3) no input uses a later day: re-running gap filling AND feature building on raw data cut off at day t
    #    must give exactly the same inputs for day t
    from .preprocess import load_pm25, gap_fill, join_weather
    cut = pd.Timestamp("2022-06-15")
    raw = load_pm25()
    early = build_features(join_weather(gap_fill(raw[raw["Date"] <= cut])[0]))[0]
    a = early[early["Date"] == cut].set_index("station_id")[C.OWN + C.SPATIAL]
    b = features[features["Date"] == cut].set_index("station_id")[C.OWN + C.SPATIAL]
    assert np.allclose(a.loc[b.index].values, b.values, equal_nan=True), "features change when the future is removed"


def run():
    print("STEP 3 - Features, target and leakage checks")
    panel = pd.read_csv(C.PANEL_FILE, parse_dates=["Date"])
    features, dist = build_features(panel)
    leakage_checks(features, panel)
    features.to_csv(C.FEATURES_FILE, index=False)
    dist.to_csv(C.DISTANCES_FILE)
    n_used = int(features["target_measured"].sum())
    print(f"  {len(features):,} feature rows; {n_used:,} with a measured next-day value (others are never used as targets)")
    print("  Leakage checks passed (target = tomorrow's measured value; measured inputs kept; "
          "inputs identical when all later data is removed)")
    print(f"  Saved {C.FEATURES_FILE.relative_to(C.ROOT)}")
    return {"feature_rows": len(features), "rows_with_target": n_used}
