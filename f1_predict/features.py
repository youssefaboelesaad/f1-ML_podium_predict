"""Pre-race features for the podium model, computed from the Milestone 1 CSVs.

This is a faithful port of Milestone 1 (final-ml.ipynb), sections 3, 5, 6.3 (data decisions),
Q3 (mechanical-status labels) and 8.1-8.7, so a row scored in the app has exactly the values the
saved model was trained on.  Nothing here touches the knowledge graph: standings are not in the
Milestone 2 schema, so (as the brief requires) they come from the CSVs with the same leakage rules:

* form features use only EARLIER races (shift(1) before rolling),
* standings are the standings after the PREVIOUS round of the same season,
* qualifying fills use only the same race (known before the start).

    table = build_feature_table(data_dir)          # one row per (raceId, driverId), all seasons
    row   = table.loc[(race_id, driver_id)]        # FEATURES + ids + the actual result

Do not edit the logic without changing Milestone 1 too: the model expects these definitions.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

SENTINEL = r"\N"

FEATURE_GROUPS = {
    "grid":             ["grid", "grid_rel", "front_row", "pit_lane_start", "field_size"],
    "qualifying":       ["quali_pos", "gap_to_pole_pct", "grid_minus_quali", "has_quali", "no_quali_time"],
    "driver_form":      ["drv_podium_rate_last5", "drv_avg_finish_last5", "drv_races_before"],
    "constructor_form": ["team_podiums_last5", "team_best_finish_last5", "team_mech_rate_last10"],
    "standings":        ["drv_pts_share", "drv_wins_before", "con_pts_share", "con_wins_before"],
}
FEATURES = [f for group in FEATURE_GROUPS.values() for f in group]
POST_RACE = ["positionOrder", "position", "positionText", "points", "laps", "time", "milliseconds",
             "fastestLap", "rank", "fastestLapTime", "fastestLapTime_s", "fastestLapSpeed", "statusId", "mechanical"]

TABLES = ["circuits", "constructors", "drivers", "races", "results", "qualifying", "status",
          "driver_standings", "constructor_standings"]

DATE_COLS = {"races": ["date", "fp1_date", "fp2_date", "fp3_date", "quali_date", "sprint_date"], "drivers": ["dob"]}
TIME_COLS = {"qualifying": ["q1", "q2", "q3"], "results": ["fastestLapTime"]}
TEXT_COLS = {"circuitRef", "name", "location", "country", "url", "constructorRef", "nationality",
             "driverRef", "code", "forename", "surname", "positionText", "status", "time"}

# Milestone 1, Q3: car-component failures (matched inside the status text, case-insensitive)
MECH_PATTERNS = [
    "engine", "gearbox", "transmission", "clutch", "hydraulic", "electric", "radiator", "suspension",
    "brake", "differential", "overheat", "mechanical", "power unit", "turbo", "fuel", "oil", "water",
    "throttle", "steering", "exhaust", "driveshaft", "halfshaft", "axle", "battery", r"\bers\b",
    "power loss", "vibration", "spark", "pneumatic", "cooling", "pump", "injection", "ignition",
    "alternator", "magneto", "crankshaft", "piston", "valve", "wheel bearing", "drivetrain",
    "technical", "distributor", "launch control",
]
EXCLUDE_PATTERNS = [
    "driver", "collision", "accident", "spun", "disqualified", "excluded", "damage", "debris",
    "puncture", "tyre", "wheel nut", "out of fuel", "fuel rig", "illness", "injur", "withdrew",
    "did not", "underweight", "safety", "physical", "fatal", "not classified", "retired", "handling",
]

# Milestone 1, 8.4b: team lineage (name in constructors.csv, first season, last season)
LINEAGE = {
    "Aston Martin line":    [("Jordan", None, 2005), ("MF1", 2006, 2006), ("Spyker MF1", 2006, 2006),
                             ("Spyker", 2007, 2007), ("Force India", 2008, 2018),
                             ("Racing Point", 2019, 2020), ("Aston Martin", 2021, None)],
    "Red Bull line":        [("Jaguar", None, 2004), ("Red Bull", 2005, None)],
    "Junior Red Bull line": [("Minardi", None, 2005), ("Toro Rosso", 2006, 2019),
                             ("AlphaTauri", 2020, 2023), ("RB F1 Team", 2024, None)],
    "Mercedes line":        [("BAR", None, 2005), ("Honda", 2006, 2008), ("Brawn", 2009, 2009),
                             ("Mercedes", 2010, None)],
    "Alpine line":          [("Benetton", None, 2001), ("Renault", 2002, None), ("Lotus F1", 2012, 2015),
                             ("Alpine F1 Team", 2021, None)],
    "Sauber line":          [("Sauber", None, None), ("BMW Sauber", 2006, 2009), ("Alfa Romeo", 2019, 2023)],
    "Caterham line":        [("Lotus", 2010, 2011), ("Caterham", 2012, 2014)],
    "Manor line":           [("Virgin", 2010, 2011), ("Marussia", 2012, 2014), ("Manor Marussia", 2015, 2016)],
}


# ---------------------------------------------------------------------------------- cleaning (M1 s.3, s.5)
def to_seconds(s):
    """'1:27.264' -> 87.264 ; '21.664' -> 21.664 ; NaN/garbage -> NaN"""
    if pd.isna(s):
        return np.nan
    s = str(s).strip().lstrip("+")
    try:
        parts = [float(p) for p in s.split(":")]
    except ValueError:
        return np.nan
    secs = 0.0
    for p in parts:
        secs = secs * 60 + p
    return secs


def load_clean(data_dir: str) -> dict[str, pd.DataFrame]:
    raw = {t: pd.read_csv(os.path.join(data_dir, f"{t}.csv"), dtype=str, keep_default_na=False) for t in TABLES}
    clean = {}
    for t, df in raw.items():
        d = df.copy().replace([SENTINEL, ""], np.nan)
        for col in d.columns:
            if col in DATE_COLS.get(t, []):
                d[col] = pd.to_datetime(d[col], errors="coerce")
            elif col in TIME_COLS.get(t, []):
                d[col + "_s"] = d[col].map(to_seconds)
            elif col not in TEXT_COLS and not col.endswith("_time"):
                converted = pd.to_numeric(d[col], errors="coerce")
                if converted.notna().sum() == d[col].notna().sum():
                    d[col] = converted
        clean[t] = d
    # grain: keep the car the driver STARTED in (grid > 0); if still tied, the best positionOrder
    r = clean["results"].copy()
    r["_started"] = (r["grid"].fillna(0) > 0).astype(int)
    r = r.sort_values(["raceId", "driverId", "_started", "positionOrder"], ascending=[True, True, False, True])
    clean["results"] = r.drop_duplicates(["raceId", "driverId"], keep="first").drop(columns="_started")
    return clean


def mechanical_status(status: pd.DataFrame) -> pd.DataFrame:
    st = status.copy()
    s = st["status"].str.lower()
    st["mechanical"] = (s.str.contains("|".join(MECH_PATTERNS), regex=True)
                        & ~s.str.contains("|".join(EXCLUDE_PATTERNS), regex=True))
    return st


# ---------------------------------------------------------------------------------- features (M1 s.6.3, s.8)
def build_feature_table(data_dir: str, clean: dict | None = None) -> pd.DataFrame:
    """Every driver-race of every season with the 20 model features, ids and the actual outcome."""
    clean = clean or load_clean(data_dir)

    # ---- data decisions (6.3): drop Indy 500 and non-starters; pit-lane start -> back of grid + flag
    base = clean["results"].merge(clean["races"][["raceId", "year", "round", "name", "date", "circuitId"]], on="raceId")
    is_indy = base["name"].str.contains("Indianapolis 500", case=False)
    non_starter = (base["grid"] == 0) & (base["laps"] == 0)
    base = base[~is_indy & ~non_starter].copy()
    base["pit_lane_start"] = ((base["grid"] == 0) & (base["laps"] > 0)).astype(int)
    back_of_grid = base.groupby("raceId")["grid"].transform("max") + 1
    base["grid"] = np.where(base["pit_lane_start"] == 1, back_of_grid, base["grid"])
    base["podium"] = (base["positionOrder"] <= 3).astype(int)

    st = mechanical_status(clean["status"])

    # ---- 8.1 chronological order + previous race of the same season
    races_o = clean["races"][["raceId", "year", "round"]].sort_values(["year", "round"]).copy()
    races_o["prev_raceId"] = races_o.groupby("year")["raceId"].shift(1).astype("Int64")
    races_o["race_seq"] = np.arange(len(races_o))
    df = (base.merge(races_o[["raceId", "prev_raceId", "race_seq"]], on="raceId")
              .sort_values(["race_seq", "grid"]).reset_index(drop=True))

    # ---- 8.2 grid
    df["field_size"] = df.groupby("raceId")["driverId"].transform("size")
    df["grid_rel"] = df["grid"] / df["field_size"]
    df["front_row"] = (df["grid"] <= 2).astype(int)

    # ---- 8.3 qualifying
    q = clean["qualifying"][["raceId", "driverId", "position", "q1_s", "q2_s", "q3_s"]].rename(columns={"position": "quali_pos"})
    q["best_q_s"] = q[["q1_s", "q2_s", "q3_s"]].min(axis=1)
    pole_time = q.groupby("raceId")["best_q_s"].transform("min")
    q["gap_to_pole_pct"] = (q["best_q_s"] - pole_time) / pole_time * 100
    df = df.merge(q[["raceId", "driverId", "quali_pos", "gap_to_pole_pct"]], on=["raceId", "driverId"], how="left")

    # ---- 8.4 driver form (past races only)
    df = df.sort_values(["race_seq", "grid"]).reset_index(drop=True)
    g = df.groupby("driverId")
    df["drv_races_before"] = g.cumcount()
    df["drv_podium_rate_last5"] = g["podium"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    df["drv_avg_finish_last5"] = g["positionOrder"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    df = df.merge(st[["statusId", "mechanical"]], on="statusId", how="left")

    # ---- 8.5 standings BEFORE the race (= after the previous round)
    ds = clean["driver_standings"][["raceId", "driverId", "points", "wins"]].rename(
        columns={"raceId": "prev_raceId", "points": "drv_pts_before", "wins": "drv_wins_before"})
    ds["prev_raceId"] = ds["prev_raceId"].astype("Int64")
    ds["leader"] = ds.groupby("prev_raceId")["drv_pts_before"].transform("max")
    ds["drv_pts_share"] = np.where(ds["leader"] > 0, ds["drv_pts_before"] / ds["leader"], 0.0)
    cs = clean["constructor_standings"][["raceId", "constructorId", "points", "wins"]].rename(
        columns={"raceId": "prev_raceId", "points": "con_pts_before", "wins": "con_wins_before"})
    cs["prev_raceId"] = cs["prev_raceId"].astype("Int64")
    cs["leader"] = cs.groupby("prev_raceId")["con_pts_before"].transform("max")
    cs["con_pts_share"] = np.where(cs["leader"] > 0, cs["con_pts_before"] / cs["leader"], 0.0)
    df = (df.merge(ds[["prev_raceId", "driverId", "drv_pts_share", "drv_wins_before"]], on=["prev_raceId", "driverId"], how="left")
            .merge(cs[["prev_raceId", "constructorId", "con_pts_share", "con_wins_before"]], on=["prev_raceId", "constructorId"], how="left"))
    for c in ["drv_pts_share", "drv_wins_before", "con_pts_share", "con_wins_before"]:
        df[c] = df[c].fillna(0)

    # ---- 8.3b qualifying fills (flags first, then same-race fills)
    df["has_quali"] = df["quali_pos"].notna().astype(int)
    df["no_quali_time"] = (df["has_quali"].eq(1) & df["gap_to_pole_pct"].isna()).astype(int)
    slowest_gap = df.groupby("raceId")["gap_to_pole_pct"].transform("max")
    df["gap_to_pole_pct"] = df["gap_to_pole_pct"].fillna(slowest_gap)
    df["quali_pos"] = df["quali_pos"].fillna(df["grid"])
    df["grid_minus_quali"] = df["grid"] - df["quali_pos"]

    # ---- 8.4b team lineage
    cons_names = clean["constructors"][["constructorId", "name"]].rename(columns={"name": "team_name"})
    cy = df[["constructorId", "year"]].drop_duplicates().merge(cons_names, on="constructorId")
    cy["team_lineage"] = pd.Series(pd.NA, index=cy.index, dtype="object")
    for line, members in LINEAGE.items():
        for name, y0, y1 in members:
            m = (cy["team_name"] == name) & cy["year"].between(y0 or 0, y1 or 9999)
            cy.loc[m, "team_lineage"] = line
    cy = cy.sort_values(["constructorId", "year"])
    new_spell = cy.groupby("constructorId")["year"].diff().gt(1)
    cy["spell"] = new_spell.groupby(cy["constructorId"]).cumsum()
    other = cy["team_lineage"].isna()
    cy.loc[other, "team_lineage"] = ("id" + cy.loc[other, "constructorId"].astype(str)
                                     + "_spell" + cy.loc[other, "spell"].astype(str))
    df = df.merge(cy[["constructorId", "year", "team_lineage"]], on=["constructorId", "year"], how="left")

    # ---- 8.4c team form by lineage (past races only)
    tr = (df.groupby(["team_lineage", "raceId", "race_seq"], as_index=False)
            .agg(team_podiums=("podium", "sum"), team_best=("positionOrder", "min"),
                 team_mech=("mechanical", "sum"), team_starts=("mechanical", "size"))
            .sort_values("race_seq"))
    tg = tr.groupby("team_lineage")
    out = tr[["team_lineage", "raceId"]].copy()
    out["team_podiums_last5"] = tg["team_podiums"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).sum())
    out["team_best_finish_last5"] = tg["team_best"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    mech = tg["team_mech"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).sum())
    starts = tg["team_starts"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).sum())
    out["team_mech_rate_last10"] = mech / starts
    df = df.merge(out, on=["team_lineage", "raceId"], how="left")

    keep = ["raceId", "driverId", "constructorId", "circuitId", "year", "round", "date", "name"] + FEATURES + \
           ["podium", "positionOrder", "race_seq"]
    table = df[keep].rename(columns={"name": "race_name"}).copy()
    table[FEATURES] = table[FEATURES].astype(float)
    assert not table.duplicated(["raceId", "driverId"]).any()
    return table.set_index(["raceId", "driverId"], drop=False).sort_index()


def load_or_build(data_dir: str, cache_path: str | None = None) -> pd.DataFrame:
    """Feature table, cached as a pickle next to the model so the app starts quickly."""
    if cache_path and os.path.exists(cache_path):
        return pd.read_pickle(cache_path)
    table = build_feature_table(data_dir)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        table.to_pickle(cache_path)
    return table
