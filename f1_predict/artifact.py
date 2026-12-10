"""The saved Milestone 1 model: one joblib file holding the fitted pipeline and everything the app needs.

Keys (written by scripts/m1_export_cell.py inside the Milestone 1 notebook, or by
scripts/rebuild_m1_model.py when the notebook cannot be re-run):

    pipeline          fitted sklearn Pipeline(impute -> scale -> LogisticRegression C=0.1)
    threshold         decision threshold chosen on validation in Milestone 1 (0.30)
    features          the 20 feature names in model order
    feature_groups    group -> features (for the explanation and the form)
    model_name        e.g. "2. LogReg C=0.1"
    shap_background   TRAINING rows after impute + scale (the LinearExplainer background used in M1 12.2)
    lime_train        TRAINING rows after imputation only (the LIME training data used in M1 12.3)
    global_shap       {feature: {"mean_abs": .., "direction": +1/-1}} on validation (M1 12.2 findings)
    ranges            {feature: {"min","p01","median","p99","max"}} on training rows (form limits/defaults)
    train_years       (2003, 2019)
    seed              42
    metrics           validation / test numbers reported in M1, for the README and the report
    versions          {"sklearn": .., "shap": ..} used when the file was written
"""
from __future__ import annotations

import os

import joblib
import numpy as np
import pandas as pd

DEFAULT_PATH = os.environ.get("F1_MODEL_PATH", os.path.join(os.path.dirname(__file__), "..", "models", "podium_model.joblib"))


def make_artifact(pipe, threshold, features, feature_groups, model_name, X_train, X_val, seed=42,
                  train_years=(2003, 2019), metrics=None) -> dict:
    """Build the artifact from a fitted pipeline and the M1 training / validation feature frames."""
    import shap
    import sklearn

    prep, lr = pipe[:-1], pipe.named_steps["model"]
    X_train = X_train[features]
    X_val = X_val[features]
    bg = prep.transform(X_train)
    explainer = shap.LinearExplainer(lr, shap.maskers.Independent(bg, max_samples=len(bg)))
    sv = explainer(prep.transform(X_val)).values
    imputed_val = pipe.named_steps["impute"].transform(X_val)
    global_shap = {}
    for k, f in enumerate(features):
        x, s = imputed_val[:, k], sv[:, k]
        direction = float(np.sign(np.corrcoef(x, s)[0, 1])) if np.std(x) > 0 and np.std(s) > 0 else 0.0
        global_shap[f] = {"mean_abs": float(np.abs(s).mean()), "direction": direction}
    ranges = {}
    for f in features:
        col = X_train[f].dropna()
        ranges[f] = {"min": float(col.min()), "p01": float(col.quantile(0.01)), "median": float(col.median()),
                     "p99": float(col.quantile(0.99)), "max": float(col.max())}
    return {"pipeline": pipe, "threshold": float(threshold), "features": list(features),
            "feature_groups": dict(feature_groups), "model_name": model_name,
            "shap_background": np.asarray(bg), "lime_train": pipe.named_steps["impute"].transform(X_train),
            "global_shap": global_shap, "ranges": ranges, "train_years": tuple(train_years), "seed": seed,
            "metrics": metrics or {}, "versions": {"sklearn": sklearn.__version__, "shap": shap.__version__}}


def save_artifact(art: dict, path: str = DEFAULT_PATH) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    joblib.dump(art, path)
    return path


def load_artifact(path: str = DEFAULT_PATH) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run scripts/m1_export_cell.py at the end of the Milestone 1 notebook "
            "(or scripts/rebuild_m1_model.py) and put the file in models/.")
    art = joblib.load(path)
    import sklearn
    saved = art.get("versions", {}).get("sklearn")
    if saved and saved.split(".")[:2] != sklearn.__version__.split(".")[:2]:
        print(f"Warning: model saved with scikit-learn {saved}, running {sklearn.__version__}. "
              "Pin the same version in requirements.txt if predictions look wrong.")
    return art


def global_top(art: dict, n: int = 5) -> pd.DataFrame:
    g = pd.DataFrame(art["global_shap"]).T.sort_values("mean_abs", ascending=False)
    return g.head(n)
