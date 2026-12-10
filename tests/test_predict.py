"""Tests for the podium prediction explainer (Member 2, Section 4).

Needs models/podium_model.joblib (and models/feature_table.pkl or F1_DATA_DIR for the data rows).
"""
import math
import os
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

from f1_predict.explain import (build_prompt, causal_flags, explain, explanation_fidelity,  # noqa: E402
                                fallback_explanation)
from f1_predict.spec import INPUTS, defaults, derive_features, validate  # noqa: E402

MODEL = os.path.join(ROOT, "models", "podium_model.joblib")
TABLE = os.path.join(ROOT, "models", "feature_table.pkl")


@pytest.fixture(scope="module")
def P():
    if not os.path.exists(MODEL):
        pytest.skip("models/podium_model.joblib missing")
    from f1_predict.predictor import PodiumPredictor
    import pandas as pd
    from f1_predict.artifact import load_artifact
    table = pd.read_pickle(TABLE) if os.path.exists(TABLE) else None
    return PodiumPredictor(load_artifact(MODEL), table)


def test_spec_is_complete_and_defaults_valid():
    assert len(INPUTS) == 17
    errs, _ = validate(defaults())
    assert errs == []


@pytest.mark.parametrize("field,value,msg", [
    ("grid", None, "required"), ("grid", 30, "between"), ("field_size", 12, "between"),
    ("gap_to_pole_pct", -1, "between"), ("drv_pts_share", 1.5, "between"), ("grid", 3.5, "whole number"),
])
def test_invalid_values_are_refused(field, value, msg):
    x = defaults()
    x[field] = value
    errs, _ = validate(x)
    assert errs and msg in errs[0]["message"]


def test_consistency_rules():
    x = defaults() | {"field_size": 18, "grid": 20}
    assert any(e["field"] == "grid" for e in validate(x)[0])
    x = defaults() | {"quali_pos": 1, "gap_to_pole_pct": 0.5}
    assert any(e["field"] == "gap_to_pole_pct" for e in validate(x)[0])
    x = defaults() | {"drv_races_before": 2, "drv_podiums_last5": 4}
    assert any(e["field"] == "drv_podiums_last5" for e in validate(x)[0])


def test_derived_features_follow_milestone1_rules():
    f = derive_features(defaults() | {"pit_lane_start": True, "grid": 3, "field_size": 20, "has_quali": False})
    assert f["grid"] == 20 and f["quali_pos"] == 20 and f["pit_lane_start"] == 1 and f["grid_minus_quali"] == 0
    f = derive_features(defaults() | {"drv_races_before": 0})
    assert math.isnan(f["drv_podium_rate_last5"]) and math.isnan(f["drv_avg_finish_last5"])
    f = derive_features(defaults() | {"grid": 2, "quali_pos": 1, "gap_to_pole_pct": 0})
    assert f["front_row"] == 1 and f["grid_minus_quali"] == 1


def test_refused_input_returns_no_probability(P):
    out = P.predict(defaults() | {"grid": 99})
    assert not out.ok and out.probability is None and out.errors


def test_post_race_fields_are_rejected(P):
    out = P.predict(defaults() | {"points": 25})
    assert not out.ok and out.errors[0]["field"] == "points"


def test_milestone1_case_reproduced(P):
    """Verstappen, 2021 Qatar GP: Milestone 1 reports p = 0.72 and the top SHAP drivers below."""
    if P.table is None:
        pytest.skip("no feature table")
    form = P.prefill({"driver": {"id": 830, "name": "Max Verstappen"}, "race": {"race_id": 1051, "exists": True}})
    assert all(v == "data" for v in form.source.values())
    out = P.predict(form.inputs, form=form)
    assert out.ok and out.feature_source == "data row"
    assert abs(out.probability - 0.724) < 0.002 and out.predicted_podium
    top = [c["feature"] for c in out.contributions[:4]]
    assert top[:3] == ["drv_podium_rate_last5", "team_best_finish_last5", "quali_pos"]
    # SHAP values add up to the model's log-odds (exact for a linear model)
    assert abs(out.base_value + sum(c["shap"] for c in out.contributions) - out.log_odds) < 1e-6
    assert abs(1 / (1 + math.exp(-out.log_odds)) - out.probability) < 1e-3


def test_chat_override_and_defaults(P):
    if P.table is None:
        pytest.skip("no feature table")
    form = P.prefill({"driver": {"id": 846, "name": "Lando Norris"}, "race": {"race_id": 1126, "exists": True},
                      "features": {"grid": 10}})
    assert form.source["grid"] == "user" and form.source["quali_pos"] == "data"
    out = P.predict(form.inputs, form=form)
    assert out.feature_source == "inputs" and out.features["grid"] == 10
    form = P.prefill({"driver": {"id": 830, "name": "Max Verstappen"},
                      "race": {"race_id": None, "exists": False, "grand_prix": "Monaco Grand Prix", "year": 2025},
                      "features": {"grid": 1, "quali_pos": 1}})
    assert form.source["grid"] == "user" and form.source["drv_races_before"] == "default"
    assert form.inputs["gap_to_pole_pct"] == 0.0
    assert P.predict(form.inputs, form=form).ok


def test_explanation_prompt_and_fallback(P):
    out = P.predict(defaults() | {"grid": 1, "quali_pos": 1, "gap_to_pole_pct": 0, "drv_podiums_last5": 4,
                                  "team_best_finish_last5": 1.5, "con_pts_share": 1.0, "con_wins_before": 5,
                                  "drv_pts_share": 0.9, "drv_wins_before": 3})
    pr = build_prompt(out, [], P.art["global_shap"])
    assert {"persona", "context", "task", "text"} <= set(pr)
    assert "pushing UP" in pr["context"] and "Milestone 1 SHAP" in pr["context"]
    txt = fallback_explanation(out)
    assert causal_flags(txt) == []
    assert explanation_fidelity(txt, out)["recall_at_k"] >= 2 / 3
    res = explain(out, [], P.art["global_shap"], llm_fn=lambda p: (_ for _ in ()).throw(ConnectionError("down")))
    assert res["error"] == "API connection error" and res["source"] == "fallback"


def test_causal_language_detector():
    assert causal_flags("He will finish third because he starts on pole") == ["because", "will finish"]
    assert causal_flags("The model relies most on his grid position") == []
