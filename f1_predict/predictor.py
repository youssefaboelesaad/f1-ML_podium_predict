"""Podium prediction (Section 4.b): load the saved Milestone 1 model, score ONE row, explain it live.

    pred = PodiumPredictor.from_paths(model_path, data_dir)       # loads, never fits
    form = pred.prefill(nlu_result.prefill)                         # chat mode: values + where each came from
    form = pred.empty_form()                                        # manual mode
    out  = pred.predict(form.inputs, form=form, lime=True)          # validates first; errors -> no probability

The model is the saved Pipeline(impute -> scale -> LogisticRegression C=0.1) with the Milestone 1
threshold (0.30).  SHAP is computed live with the same explainer as Milestone 1 12.2
(LinearExplainer, background = ALL training rows after impute + scale); LIME uses the 12.3 setup
(LimeTabularExplainer on imputed training rows, discretize_continuous=True, 5000 samples, seed 42).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from .artifact import DEFAULT_PATH, load_artifact
from .features import FEATURES, POST_RACE, load_or_build
from .spec import FRIENDLY, INPUT_NAMES, defaults, derive_features, inputs_from_features, validate


@dataclass
class FormState:
    """What the prediction view shows. source[name] is 'user' | 'data' | 'default' (grey) | 'derived'."""
    inputs: dict
    source: dict
    context: dict = field(default_factory=dict)      # driver, race, constructor, date, actual result
    warnings: list = field(default_factory=list)
    data_features: dict | None = None                 # exact model row from the data, if the race is known
    data_inputs: dict | None = None

    def to_dict(self):
        return asdict(self)


@dataclass
class Prediction:
    ok: bool
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    features: dict = field(default_factory=dict)
    probability: float | None = None
    predicted_podium: bool | None = None
    threshold: float | None = None
    base_value: float | None = None                   # SHAP expected value (log-odds)
    log_odds: float | None = None
    contributions: list = field(default_factory=list)  # sorted by |shap|: feature, label, value, shap, pp
    lime: list = field(default_factory=list)
    lime_local_pred: float | None = None
    context: dict = field(default_factory=dict)
    feature_source: str = ""                          # 'data row' | 'inputs'

    def to_dict(self):
        return asdict(self)

    def top(self, sign: int, k: int = 3) -> list[dict]:
        rows = [c for c in self.contributions if (c["shap"] > 0) == (sign > 0) and c["shap"] != 0]
        return rows[:k]


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


class PodiumPredictor:
    def __init__(self, artifact: dict, table: pd.DataFrame | None = None, names: dict | None = None):
        import shap
        self.art = artifact
        self.pipe = artifact["pipeline"]
        self.threshold = float(artifact["threshold"])
        self.features = artifact["features"]
        assert self.features == FEATURES, "saved model features differ from f1_predict/features.py"
        self.prep, self.lr = self.pipe[:-1], self.pipe.named_steps["model"]
        bg = artifact["shap_background"]
        # full training background (all rows), which reproduces the Milestone 1 12.2 values; newer shap
        # versions would otherwise subsample 100 rows and shift the base value
        self.explainer = shap.LinearExplainer(self.lr, shap.maskers.Independent(bg, max_samples=len(bg)))
        self._lime = None
        self.table = table
        self.names = names or {}

    @classmethod
    def from_paths(cls, model_path: str = DEFAULT_PATH, data_dir: str | None = None, cache_path: str | None = None):
        art = load_artifact(model_path)
        table, names = None, {}
        if data_dir:
            import os
            cache_path = cache_path or os.path.join(os.path.dirname(os.path.abspath(model_path)), "feature_table.pkl")
            table = load_or_build(data_dir, cache_path)
            names = _load_names(data_dir)
        return cls(art, table, names)

    # ------------------------------------------------------------------ forms
    def empty_form(self) -> FormState:
        return FormState(defaults(), {k: "default" for k in INPUT_NAMES},
                         warnings=["Grey values are defaults (typical values from the training data): change them."])

    def row_for(self, race_id: int, driver_id: int) -> pd.Series | None:
        if self.table is None:
            return None
        key = (int(race_id), int(driver_id))
        return self.table.loc[key] if key in self.table.index else None

    def context_for(self, row: pd.Series) -> dict:
        drv = self.names.get("drivers", {}).get(int(row["driverId"]), str(int(row["driverId"])))
        con = self.names.get("constructors", {}).get(int(row["constructorId"]), str(int(row["constructorId"])))
        return {"race_id": int(row["raceId"]), "driver_id": int(row["driverId"]), "driver": drv,
                "constructor_id": int(row["constructorId"]), "constructor": con, "circuit_id": int(row["circuitId"]),
                "race": f"{row['year']} {row['race_name']}", "race_name": row["race_name"], "year": int(row["year"]),
                "date": pd.Timestamp(row["date"]).date().isoformat(),
                "actual_finish": int(row["positionOrder"]), "actual_podium": bool(row["podium"])}

    def prefill(self, prefill: dict) -> FormState:
        """Chat mode: start from the real pre-race row when the race is in the data, then apply what the user said."""
        form = self.empty_form()
        prefill = prefill or {}
        drv, race = prefill.get("driver"), prefill.get("race")
        hints = dict(prefill.get("features") or {})
        if drv:
            form.context.update(driver=drv.get("name"), driver_id=drv.get("id"))
        if race:
            form.context.update(race=f"{race.get('year') or ''} {race.get('grand_prix')}".strip(), race_id=race.get("race_id"))
        row = self.row_for(race["race_id"], drv["id"]) if (drv and race and race.get("race_id")) else None
        if row is not None:
            form.data_features = {f: float(row[f]) for f in FEATURES}
            form.data_inputs = inputs_from_features(form.data_features)
            form.inputs = dict(form.data_inputs)
            form.source = {k: "data" for k in INPUT_NAMES}
            form.context.update(self.context_for(row))
            form.warnings = ["Values come from the data as they stood before the race (Milestone 1 leakage rules)."]
        elif drv and race and race.get("race_id"):
            form.warnings.append(f"{drv.get('name')} has no entry in the {form.context.get('race')} in the data: "
                                 "grey values are defaults, please fill them in.")
        elif race and race.get("exists") is False:
            form.warnings.append(f"The {form.context.get('race')} is not in the data (1950-2024): grey values are defaults.")
        # what the user typed in the chat wins over data and defaults
        if hints.get("pit_lane_start"):
            form.inputs["pit_lane_start"], form.source["pit_lane_start"] = True, "user"
        if hints.get("grid"):
            form.inputs["grid"], form.source["grid"] = int(hints["grid"]), "user"
        elif hints.get("front_row") and form.source["grid"] != "data":
            form.inputs["grid"], form.source["grid"] = 2, "user"
            form.warnings.append("'Front row' was read as grid slot 2 (the slower front-row slot); change it to 1 for pole.")
        if hints.get("quali_pos"):
            form.inputs["quali_pos"], form.source["quali_pos"] = int(hints["quali_pos"]), "user"
            form.inputs["has_quali"], form.source["has_quali"] = True, "user"
        elif hints.get("grid") and form.source["quali_pos"] == "default":
            form.inputs["quali_pos"], form.source["quali_pos"] = int(hints["grid"]), "derived"
        if form.inputs.get("quali_pos") == 1 and form.source.get("gap_to_pole_pct") != "data":
            form.inputs["gap_to_pole_pct"], form.source["gap_to_pole_pct"] = 0.0, "derived"
        return form

    # ------------------------------------------------------------------ prediction
    def predict(self, inputs: dict, form: FormState | None = None, lime: bool = False) -> Prediction:
        leaked = set(inputs) & set(POST_RACE)
        if leaked:
            return Prediction(False, errors=[{"field": f, "label": f, "message": "is post-race information and cannot be an input."}
                                             for f in sorted(leaked)])
        errors, warnings = validate(inputs)
        if errors:
            return Prediction(False, errors=errors, warnings=warnings, context=(form.context if form else {}))
        if form is not None and form.data_features is not None and _same(inputs, form.data_inputs):
            feats, src = dict(form.data_features), "data row"
        else:
            feats, src = derive_features(inputs), "inputs"
        X = pd.DataFrame([[feats[f] for f in FEATURES]], columns=FEATURES)
        p = float(self.pipe.predict_proba(X)[:, 1][0])
        sv = self.explainer(self.prep.transform(X))
        phi, base = sv.values[0], float(np.ravel(sv.base_values)[0])
        logit = base + float(phi.sum())
        imputed = self.pipe.named_steps["impute"].transform(X)[0]
        contrib = []
        for k, f in enumerate(FEATURES):
            pp = (_sigmoid(logit) - _sigmoid(logit - phi[k])) * 100      # probability points this feature adds
            contrib.append({"feature": f, "label": FRIENDLY[f], "value": _num(feats[f]), "value_used": _num(imputed[k]),
                            "imputed": bool(isinstance(feats[f], float) and math.isnan(feats[f])),
                            "shap": float(phi[k]), "pp": round(float(pp), 1)})
        contrib.sort(key=lambda c: abs(c["shap"]), reverse=True)
        out = Prediction(True, warnings=warnings, features={f: _num(feats[f]) for f in FEATURES}, probability=round(p, 4),
                         predicted_podium=p >= self.threshold, threshold=self.threshold, base_value=base,
                         log_odds=logit, contributions=contrib, context=(form.context if form else {}), feature_source=src)
        if lime:
            out.lime, out.lime_local_pred = self._lime_explain(imputed)
        return out

    def _lime_explain(self, imputed_row):
        from lime.lime_tabular import LimeTabularExplainer
        if self._lime is None:
            self._lime = LimeTabularExplainer(self.art["lime_train"], feature_names=FEATURES,
                                              class_names=["no podium", "podium"], mode="classification",
                                              discretize_continuous=True, random_state=self.art.get("seed", 42))
        fn = lambda a: self.pipe.predict_proba(pd.DataFrame(a, columns=FEATURES))  # noqa: E731
        exp = self._lime.explain_instance(imputed_row, fn, num_features=10, num_samples=5000)
        return [{"condition": c, "weight": round(float(w), 4)} for c, w in exp.as_list()], float(exp.local_pred[0])

    # ------------------------------------------------------------------ plots
    def shap_figure(self, pred: Prediction, max_display: int = 12):
        """SHAP waterfall for the scored row (feature values shown on their original scale)."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import shap
        by_f = {c["feature"]: c for c in pred.contributions}
        exp = shap.Explanation(values=np.array([by_f[f]["shap"] for f in FEATURES]), base_values=pred.base_value,
                               data=np.array([by_f[f]["value_used"] for f in FEATURES]),
                               feature_names=[FRIENDLY[f] for f in FEATURES])
        plt.figure()
        shap.plots.waterfall(exp, max_display=max_display, show=False)
        fig = plt.gcf()
        fig.suptitle(f"Why the model says {pred.probability:.0%} (log-odds; red pushes up, blue pushes down)", fontsize=10)
        fig.tight_layout()
        return fig

    def lime_figure(self, pred: Prediction):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        rows = pred.lime[::-1]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh([r["condition"] for r in rows], [r["weight"] for r in rows],
                color=["#c0392b" if r["weight"] > 0 else "#2471a3" for r in rows])
        ax.axvline(0, color="grey", lw=1)
        ax.set_title(f"LIME (local model {pred.lime_local_pred:.2f} vs real {pred.probability:.2f})", fontsize=10)
        fig.tight_layout()
        return fig


def _same(a: dict, b: dict | None) -> bool:
    if b is None:
        return False
    for k in INPUT_NAMES:
        x, y = a.get(k), b.get(k)
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
            if abs(float(x) - float(y)) > 1e-9:
                return False
        elif x != y:
            return False
    return True


def _num(v):
    if v is None:
        return None
    v = float(v)
    return None if math.isnan(v) else v


def _load_names(data_dir: str) -> dict:
    import os
    d = pd.read_csv(os.path.join(data_dir, "drivers.csv"), dtype=str, keep_default_na=False)
    c = pd.read_csv(os.path.join(data_dir, "constructors.csv"), dtype=str, keep_default_na=False)
    return {"drivers": {int(r.driverId): f"{r.forename} {r.surname}" for r in d.itertuples()},
            "constructors": {int(r.constructorId): r.name for r in c.itertuples()}}
