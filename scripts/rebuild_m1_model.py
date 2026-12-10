"""Rebuild the Milestone 1 final model OUTSIDE the app (only if the notebook export cell cannot be run).

The preferred path is scripts/m1_export_cell.py inside the Milestone 1 notebook: that saves the
exact fitted object.  This script is the fallback: it recomputes the features with
f1_predict/features.py (a port of the notebook), refits the same model on the same rows
(LogReg C=0.1, train 2003-2019, threshold picked on validation 2020-2021 by F1) and refuses to
save unless the validation numbers match the ones reported in Milestone 1.

The app itself never fits anything; it only loads models/podium_model.joblib.

    python scripts/rebuild_m1_model.py --data-dir $F1_DATA_DIR [--check-against m1_model_df.csv]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sklearn.impute import SimpleImputer                      # noqa: E402
from sklearn.linear_model import LogisticRegression           # noqa: E402
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score  # noqa: E402
from sklearn.pipeline import Pipeline                         # noqa: E402
from sklearn.preprocessing import StandardScaler              # noqa: E402

from f1_predict.artifact import DEFAULT_PATH, make_artifact, save_artifact  # noqa: E402
from f1_predict.features import FEATURE_GROUPS, FEATURES, build_feature_table  # noqa: E402

M1_VAL_PR_AUC, M1_THRESHOLD = 0.732, 0.30           # reported in Milestone 1, 10.4 and 10.10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.environ.get("F1_DATA_DIR"))
    ap.add_argument("--out", default=DEFAULT_PATH)
    ap.add_argument("--check-against", help="m1_model_df.csv written by the notebook export cell")
    ap.add_argument("--force", action="store_true", help="save even if the numbers differ from M1")
    a = ap.parse_args()
    if not a.data_dir:
        sys.exit("set --data-dir or F1_DATA_DIR to the Milestone 1 CSV folder")

    table = build_feature_table(a.data_dir)
    feat_cache = os.path.join(os.path.dirname(os.path.abspath(a.out)), "feature_table.pkl")
    table.to_pickle(feat_cache)
    print(f"feature table: {len(table)} rows -> {feat_cache}")

    if a.check_against:
        nb = pd.read_csv(a.check_against).set_index(["raceId", "driverId"])
        common = nb.index.intersection(table.index)
        diff = (table.loc[common, FEATURES] - nb.loc[common, FEATURES]).abs().max()
        print(f"compared {len(common)} rows with the notebook; largest difference per feature:")
        print(diff.round(6).to_string())
        assert (diff.fillna(0) < 1e-6).all(), "features.py does not reproduce the notebook"

    t = table[table["year"] >= 2003]
    tr, va, te = t[t["year"] <= 2019], t[t["year"].between(2020, 2021)], t[t["year"] >= 2022]
    pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                     ("model", LogisticRegression(C=0.1, max_iter=1000))]).fit(tr[FEATURES], tr["podium"])
    p_va = pipe.predict_proba(va[FEATURES])[:, 1]
    thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)
    thr = float(thresholds[int(np.argmax([f1_score(va["podium"], p_va >= x, zero_division=0) for x in thresholds]))])

    def m(y, p):
        yh = p >= thr
        return {"PR-AUC": round(average_precision_score(y, p), 4), "ROC-AUC": round(roc_auc_score(y, p), 4),
                "F1": round(f1_score(y, yh), 4), "Precision": round(precision_score(y, yh), 4),
                "Recall": round(recall_score(y, yh), 4)}
    metrics = {"validation": m(va["podium"], p_va), "test": m(te["podium"], pipe.predict_proba(te[FEATURES])[:, 1])}
    print(f"rows train/val/test: {len(tr)}/{len(va)}/{len(te)}  (M1: 6821/779/1356)")
    print("threshold", thr, metrics)
    ok = abs(metrics["validation"]["PR-AUC"] - M1_VAL_PR_AUC) < 0.002 and abs(thr - M1_THRESHOLD) < 1e-9
    if not ok and not a.force:
        sys.exit("validation PR-AUC / threshold differ from Milestone 1: not saving (use --force to override)")
    art = make_artifact(pipe, thr, FEATURES, FEATURE_GROUPS, "2. LogReg C=0.1 (rebuilt)", tr, va, metrics=metrics)
    print("saved", save_artifact(art, a.out))


if __name__ == "__main__":
    main()
