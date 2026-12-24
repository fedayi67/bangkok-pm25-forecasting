"""Step 2 - Cleaning and leak-free gap filling (notebook 1, sections 1-4).

1. Load the four yearly PM2.5 files, keep the 12 stations, set negative readings to missing, drop
   rows without a date, fix the mislabelled 29 June 2021 row, and put every station on a complete daily calendar.
2. Fill missing readings ONLY for use as inputs, using information available at the end of that same day:
   the other stations' mean that day x this station's median ratio to them over the previous 30 days.
   Missing readings are never used as targets (step 3).
3. Join the daily weather.
"""
import numpy as np
import pandas as pd

from . import config as C


def load_pm25():
    parts = []
    for year, fname in C.RAW_PM25_FILES.items():
        raw = pd.read_csv(C.RAW_DIR / fname, encoding="tis-620")
        raw["Date"] = pd.to_datetime(raw["Date"], format="%m/%d/%Y", errors="coerce")
        if year == 2021:
            # The 2021 file has two rows labelled 30 June and none for 29 June: the first is 29 June.
            dup = raw.index[raw["Date"] == pd.Timestamp("2021-06-30")]
            if len(dup) == 2 and (raw["Date"] == pd.Timestamp("2021-06-29")).sum() == 0:
                raw.loc[dup[0], "Date"] = pd.Timestamp("2021-06-29")
        parts.append(raw.loc[raw["Date"].notna(), ["Date"] + C.STATIONS])

    long = pd.concat(parts, ignore_index=True).melt(id_vars="Date", var_name="station_id", value_name="pm25")
    long["pm25"] = pd.to_numeric(long["pm25"], errors="coerce")
    long.loc[long["pm25"] < 0, "pm25"] = np.nan                       # sensor errors
    long = long.drop_duplicates(subset=["Date", "station_id", "pm25"])
    pm = long.groupby(["Date", "station_id"], as_index=False)["pm25"].mean()

    calendar = pd.MultiIndex.from_product([pd.date_range(C.FIRST_DAY, C.LAST_DAY), C.STATIONS],
                                          names=["Date", "station_id"])
    pm = pm.set_index(["Date", "station_id"]).reindex(calendar).reset_index()
    return pm.rename(columns={"pm25": "pm25_obs"}).sort_values(["station_id", "Date"]).reset_index(drop=True)


def neighbour_mean(wide):
    """Mean of the OTHER stations that reported that day (NaN if none did)."""
    tot, cnt = wide.sum(axis=1, min_count=1), wide.notna().sum(axis=1)
    return {s: (tot.fillna(0) - wide[s].fillna(0)).div((cnt - wide[s].notna()).replace(0, np.nan))
            for s in wide.columns}


def ratio_to_neighbours(wide, nbr):
    """Each station's median ratio to its neighbours over the 30 reported days BEFORE each day."""
    out = {}
    for s in wide.columns:
        r = wide[s] / nbr[s]
        r30 = r.shift(1).rolling(30, min_periods=5).median()
        rall = r.shift(1).expanding(min_periods=1).median()
        out[s] = r30.fillna(rall).fillna(1.0)
    return out


def gap_fill(pm):
    wide = pm.pivot(index="Date", columns="station_id", values="pm25_obs")[C.STATIONS]
    nbr = neighbour_mean(wide)
    ratio = ratio_to_neighbours(wide, nbr)

    filled = wide.copy()
    for s in C.STATIONS:
        filled[s] = filled[s].fillna(ratio[s] * nbr[s])
    filled = filled.ffill()                                         # only if NO station reported that day
    assert filled.notna().all().all()

    # How accurate is the fill? Recreate every measured reading (from Feb 2020) and compare.
    est = pd.DataFrame({s: ratio[s] * nbr[s] for s in C.STATIONS})
    ok = wide.notna() & est.notna() & (wide.index >= "2020-02-01")[:, None]
    fill_mae = float((est - wide).abs()[ok].stack().mean())

    pm = pm.merge(filled.stack().rename("pm25_input").reset_index(), on=["Date", "station_id"], how="left")
    aux = pd.DataFrame({"nbr_mean_measured": pd.DataFrame(nbr).stack(), "ratio_to_nbr_30d": pd.DataFrame(ratio).stack()})
    aux.index.names = ["Date", "station_id"]
    pm = pm.merge(aux.reset_index(), on=["Date", "station_id"], how="left")
    return pm, fill_mae


def join_weather(pm):
    wx = pd.read_csv(C.RAW_DIR / C.RAW_WEATHER_FILE, parse_dates=["Date"])
    wx = wx.drop(columns=[c for c in ["pm25"] if c in wx.columns])
    wx_cols = [c for c in wx.columns if c not in ("Date", "station_id", "station_name", "station_latitude", "station_longitude")]
    panel = pm.merge(wx, on=["Date", "station_id"], how="left")
    panel["weather_copied_from_previous_day"] = panel["temperature_2m"].isna()
    meta = ["station_name", "station_latitude", "station_longitude"]
    panel[meta] = panel.groupby("station_id")[meta].transform(lambda c: c.ffill().bfill())
    panel[wx_cols] = panel.groupby("station_id")[wx_cols].ffill()       # previous day only, never a later day
    assert panel[wx_cols].notna().all().all(), "weather has gaps that cannot be filled from earlier days"
    return panel


def run():
    print("STEP 2 - Cleaning and leak-free gap filling")
    pm = load_pm25()
    n_missing = int(pm["pm25_obs"].isna().sum())
    pm, fill_mae = gap_fill(pm)
    panel = join_weather(pm)
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    panel.to_csv(C.PANEL_FILE, index=False)
    print(f"  {pm['Date'].nunique()} days x {len(C.STATIONS)} stations = {len(pm):,} station-days; "
          f"{n_missing} missing readings ({100 * n_missing / len(pm):.2f}%) filled for input use only")
    print(f"  Neighbour fill error when recreating known readings: MAE {fill_mae:.2f} µg/m³")
    print(f"  Weather copied from the previous day: {int(panel['weather_copied_from_previous_day'].sum())} station-days")
    print(f"  Saved {C.PANEL_FILE.relative_to(C.ROOT)}")
    return {"station_days": len(pm), "missing_readings": n_missing, "gap_fill_mae": fill_mae}
