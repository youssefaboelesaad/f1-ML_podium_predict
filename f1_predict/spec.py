"""Manual pre-race input for the podium model (Section 4.a, input mode 2): form design + validation.

The user fills 17 inputs, not the 20 raw model features: the other features are DERIVED so the row
can never be internally inconsistent (grid_rel = grid / field size, front_row = grid <= 2,
grid_minus_quali = grid - qualifying position, the has_quali / no_quali_time flags, the
pit-lane rule of Milestone 1).

Valid ranges come from the data the model describes (all driver-races 2003-2024 after the
Milestone 1 cleaning; numbers in RANGE_EVIDENCE).  A missing value, or one outside its range, is
refused with a message and NO probability is returned.  Ranges are hard limits; values inside the
range but rarely seen get a warning only.

Member 4 builds the Streamlit widgets from INPUTS (label, type, min, max, step, unit, help) and
calls validate(); the prediction view greys out values whose source is "default".
"""
from __future__ import annotations

import math

# 2003-2024 rows used by the model (n = 8,956), Milestone 1 cleaning applied: min / 1% / median / 99% / max
RANGE_EVIDENCE = {
    "field_size": "17 / 19 / 20 / 24 / 24 cars",
    "grid": "1 / 1 / 11 / 23 / 24",
    "gap_to_pole_pct": "0 / 0 / 1.75 / 14.8 / 45.6 % (the 45.6% value is one wet session)",
    "drv_races_before": "0 / 1 / 82 / 340 / 403 races (Alonso is the most experienced)",
    "drv_avg_finish_last5": "1 / 1.4 / 11.4 / 20 / 24",
    "team_podiums_last5": "0 / 0 / 0 / 9 / 10 (two cars x five races)",
    "team_best_finish_last5": "1 / 1 / 8.6 / 18.4 / 20.6",
    "team_mech_rate_last10": "0 / 0 / 0.10 / 0.44 / 1.0",
    "drv_wins_before": "0 / 0 / 0 / 7 / 18 (2023 Verstappen before the last round)",
    "con_wins_before": "0 / 0 / 0 / 11.5 / 20",
}

INPUTS = [
    # name, label, type, min, max, step, unit, help, default
    dict(name="field_size", label="Cars on the grid", type="int", min=17, max=24, step=1, unit="cars", default=20,
         help="How many drivers start this race. Every race from 2003 to 2024 had 17-24 starters."),
    dict(name="pit_lane_start", label="Starts from the pit lane", type="bool", default=False,
         help="Tick if the car starts from the pit lane. As in Milestone 1, the grid slot is then set to the back of the grid."),
    dict(name="grid", label="Grid position", type="int", min=1, max=24, step=1, unit="slot", default=11,
         help="Starting slot after penalties (1 = pole). Must be between 1 and the number of cars."),
    dict(name="has_quali", label="Has a qualifying result", type="bool", default=True,
         help="Untick only if the driver has no qualifying record at all; the qualifying position is then taken as the grid slot."),
    dict(name="quali_pos", label="Qualifying position", type="int", min=1, max=24, step=1, unit="place", default=11,
         help="Classification in qualifying before any grid penalty (1 = fastest)."),
    dict(name="no_quali_time", label="Set no lap time in qualifying", type="bool", default=False,
         help="Tick if he took part in qualifying but set no time (crash, failure). His gap to pole is then filled as 'slowest'."),
    dict(name="gap_to_pole_pct", label="Gap to pole in qualifying", type="float", min=0.0, max=20.0, step=0.01, unit="%",
         default=1.75, help="(his best qualifying lap - pole lap) / pole lap x 100. 0 for the pole sitter; 99% of drivers are within 15%."),
    dict(name="drv_races_before", label="Career races before this one", type="int", min=0, max=420, step=1, unit="races",
         default=82, help="Race starts before this race (0 = debut). The most experienced driver in the data had 403."),
    dict(name="drv_podiums_last5", label="Podiums in his last 5 races", type="int", min=0, max=5, step=1, unit="podiums",
         default=0, help="Top-three finishes in his previous five races (fewer if he has started fewer than five)."),
    dict(name="drv_avg_finish_last5", label="Average finish, last 5 races", type="float", min=1.0, max=24.0, step=0.1,
         unit="place", default=11.4, help="Average finishing place (retirements count with their classified order) over his previous five races."),
    dict(name="team_podiums_last5", label="Team podiums, last 5 races", type="int", min=0, max=10, step=1, unit="podiums",
         default=0, help="Podiums scored by both of the team's cars in the team's previous five races (max 10)."),
    dict(name="team_best_finish_last5", label="Team's average best finish, last 5 races", type="float", min=1.0, max=24.0,
         step=0.1, unit="place", default=8.6, help="For each of the team's previous five races take its better car's finish, then average."),
    dict(name="team_mech_rate_last10", label="Team car-failure rate, last 10 races", type="float", min=0.0, max=1.0,
         step=0.01, unit="share", default=0.10, help="Share of the team's starts in its previous 10 races that ended with a mechanical failure (0-1)."),
    dict(name="drv_pts_share", label="Driver points vs leader before the race", type="float", min=0.0, max=1.0, step=0.01,
         unit="share", default=0.10, help="His championship points divided by the leader's, before this race (1 = he leads, 0 at round 1)."),
    dict(name="drv_wins_before", label="Driver wins this season so far", type="int", min=0, max=24, step=1, unit="wins",
         default=0, help="Wins earlier this season (0 at round 1). A season has at most 24 races."),
    dict(name="con_pts_share", label="Team points vs leading team before the race", type="float", min=0.0, max=1.0,
         step=0.01, unit="share", default=0.13, help="The team's constructors' points divided by the leading team's, before this race."),
    dict(name="con_wins_before", label="Team wins this season so far", type="int", min=0, max=24, step=1, unit="wins",
         default=0, help="Wins by either of the team's cars earlier this season."),
]
SPEC = {i["name"]: i for i in INPUTS}
INPUT_NAMES = [i["name"] for i in INPUTS]

FRIENDLY = {   # model feature -> wording for the explanation (non-technical)
    "grid": "grid position", "grid_rel": "grid position relative to the field", "front_row": "starting on the front row",
    "pit_lane_start": "pit-lane start", "field_size": "number of cars", "quali_pos": "qualifying position",
    "gap_to_pole_pct": "gap to pole in qualifying", "grid_minus_quali": "grid penalty (grid vs qualifying)",
    "has_quali": "having a qualifying result", "no_quali_time": "no qualifying lap time",
    "drv_podium_rate_last5": "recent podium rate (last 5 races)", "drv_avg_finish_last5": "recent average finish (last 5 races)",
    "drv_races_before": "experience (races before)", "team_podiums_last5": "team podiums in the last 5 races",
    "team_best_finish_last5": "team's recent best finishes", "team_mech_rate_last10": "team's recent car-failure rate",
    "drv_pts_share": "championship points vs the leader", "drv_wins_before": "wins so far this season",
    "con_pts_share": "team points vs the leading team", "con_wins_before": "team wins so far this season",
}


def _missing(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or v == ""


def validate(inputs: dict) -> tuple[list[dict], list[str]]:
    """-> (errors, warnings).  Any error means: show the messages, return no probability."""
    errors, warnings = [], []

    def err(name, msg):
        errors.append({"field": name, "label": SPEC[name]["label"], "message": msg})

    for s in INPUTS:
        n, v = s["name"], inputs.get(s["name"])
        if s["type"] == "bool":
            continue
        if n == "quali_pos" and not inputs.get("has_quali", True):
            continue
        if n == "gap_to_pole_pct" and (inputs.get("no_quali_time") or not inputs.get("has_quali", True)):
            continue
        if n == "grid" and inputs.get("pit_lane_start"):
            continue
        if n in ("drv_podiums_last5", "drv_avg_finish_last5") and inputs.get("drv_races_before") == 0:
            continue                                                     # debut: no form exists
        if _missing(v):
            err(n, "is required.")
            continue
        try:
            x = float(v)
        except (TypeError, ValueError):
            err(n, f"must be a number, got {v!r}.")
            continue
        if s["type"] == "int" and not float(x).is_integer():
            err(n, "must be a whole number.")
            continue
        if not (s["min"] <= x <= s["max"]):
            err(n, f"must be between {s['min']} and {s['max']} {s.get('unit', '')} (range seen in 2003-2024 data); got {v}.")
    if errors:
        return errors, warnings

    fs = int(inputs["field_size"])
    if not inputs.get("pit_lane_start") and int(inputs["grid"]) > fs:
        err("grid", f"cannot be behind the last car: {inputs['grid']} > {fs} cars.")
    if inputs.get("has_quali", True) and int(inputs["quali_pos"]) > fs:
        err("quali_pos", f"cannot be larger than the number of cars ({fs}).")
    if inputs.get("has_quali", True) and not inputs.get("no_quali_time"):
        if int(inputs["quali_pos"]) == 1 and float(inputs["gap_to_pole_pct"]) != 0:
            err("gap_to_pole_pct", "must be 0 for the driver who qualified first.")
        if int(inputs["quali_pos"]) > 1 and float(inputs["gap_to_pole_pct"]) == 0:
            warnings.append("A gap of 0% for a non-pole qualifier means an exact tie with pole.")
    rb = int(inputs["drv_races_before"])
    if rb > 0 and int(inputs["drv_podiums_last5"]) > min(5, rb):
        err("drv_podiums_last5", f"cannot exceed the number of previous races ({min(5, rb)}).")
    if int(inputs["drv_wins_before"]) > 0 and float(inputs["drv_pts_share"]) == 0:
        err("drv_pts_share", "cannot be 0 if he has already won a race this season.")
    if int(inputs["con_wins_before"]) < int(inputs["drv_wins_before"]):
        err("con_wins_before", "cannot be lower than the driver's own wins this season.")
    if int(inputs["con_wins_before"]) > 0 and float(inputs["con_pts_share"]) == 0:
        err("con_pts_share", "cannot be 0 if the team has already won this season.")
    if float(inputs.get("gap_to_pole_pct") or 0) > 15:
        warnings.append("A gap to pole above 15% is very rare (wet sessions only); the model has seen few such rows.")
    return errors, warnings


def derive_features(inputs: dict) -> dict:
    """17 validated inputs -> the 20 model features, with the Milestone 1 rules."""
    fs = int(inputs["field_size"])
    pit = bool(inputs.get("pit_lane_start"))
    grid = fs if pit else int(inputs["grid"])              # M1: pit-lane start -> back of the grid
    has_q = bool(inputs.get("has_quali", True))
    no_time = bool(inputs.get("no_quali_time")) and has_q
    quali = int(inputs["quali_pos"]) if has_q else grid       # M1: no record -> qualifying position = grid
    gap = 14.8 if (no_time or not has_q) else float(inputs["gap_to_pole_pct"])   # "slowest gap" ~ 99th pct
    rb = int(inputs["drv_races_before"])
    if rb == 0:
        rate, avg = float("nan"), float("nan")              # debut: no past races (M1 leaves NaN, imputed)
    else:
        rate = int(inputs["drv_podiums_last5"]) / min(5, rb)
        avg = float(inputs["drv_avg_finish_last5"])
    return {"grid": float(grid), "grid_rel": grid / fs, "front_row": float(grid <= 2), "pit_lane_start": float(pit),
            "field_size": float(fs), "quali_pos": float(quali), "gap_to_pole_pct": gap,
            "grid_minus_quali": float(grid - quali), "has_quali": float(has_q), "no_quali_time": float(no_time),
            "drv_podium_rate_last5": rate, "drv_avg_finish_last5": avg, "drv_races_before": float(rb),
            "team_podiums_last5": float(inputs["team_podiums_last5"]),
            "team_best_finish_last5": float(inputs["team_best_finish_last5"]),
            "team_mech_rate_last10": float(inputs["team_mech_rate_last10"]),
            "drv_pts_share": float(inputs["drv_pts_share"]), "drv_wins_before": float(inputs["drv_wins_before"]),
            "con_pts_share": float(inputs["con_pts_share"]), "con_wins_before": float(inputs["con_wins_before"])}


def inputs_from_features(f: dict) -> dict:
    """Inverse of derive_features for a row computed from the data (chat pre-fill)."""
    def num(v, default=None):
        return default if v is None or (isinstance(v, float) and math.isnan(v)) else v
    rb = int(num(f["drv_races_before"], 0))
    rate = num(f["drv_podium_rate_last5"])
    return {"field_size": int(f["field_size"]), "pit_lane_start": bool(f["pit_lane_start"]),
            "grid": int(f["grid"]), "has_quali": bool(f["has_quali"]), "quali_pos": int(f["quali_pos"]),
            "no_quali_time": bool(f["no_quali_time"]), "gap_to_pole_pct": round(float(f["gap_to_pole_pct"]), 3),
            "drv_races_before": rb,
            "drv_podiums_last5": int(round(rate * min(5, rb))) if rate is not None and rb > 0 else 0,
            "drv_avg_finish_last5": round(float(num(f["drv_avg_finish_last5"], 11.4)), 2),
            "team_podiums_last5": int(num(f["team_podiums_last5"], 0)),
            "team_best_finish_last5": round(float(num(f["team_best_finish_last5"], 8.6)), 2),
            "team_mech_rate_last10": round(float(num(f["team_mech_rate_last10"], 0.10)), 3),
            "drv_pts_share": round(float(f["drv_pts_share"]), 4), "drv_wins_before": int(f["drv_wins_before"]),
            "con_pts_share": round(float(f["con_pts_share"]), 4), "con_wins_before": int(f["con_wins_before"])}


def defaults() -> dict:
    return {i["name"]: i["default"] for i in INPUTS}
