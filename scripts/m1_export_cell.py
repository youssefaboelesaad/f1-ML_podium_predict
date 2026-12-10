# ======================================================================================
# PASTE THIS AS THE LAST CELL OF THE MILESTONE 1 NOTEBOOK (final-ml.ipynb) AND RUN IT.
# It saves the FINAL model (logistic regression C=0.1, threshold 0.30) together with its
# preprocessing and the SHAP/LIME setup of section 12, so Milestone 3 can LOAD it and never
# retrain.  Download /kaggle/working/podium_model.joblib (+ the CSV) and put them in models/.
# It uses only variables the notebook already defines:
#   FINAL_PIPE, FINAL_THR, FINAL_NAME, FEATURES, FEATURE_GROUPS, X_tr, X_va, SEED, results
# ======================================================================================
import joblib, shap, sklearn
import numpy as np, pandas as pd

prep, lr = FINAL_PIPE[:-1], FINAL_PIPE.named_steps["model"]
bg = prep.transform(X_tr)                                     # same background as 12.2
sv = shap.LinearExplainer(lr, shap.maskers.Independent(bg, max_samples=len(bg)))(prep.transform(X_va)).values
imp_va = FINAL_PIPE.named_steps["impute"].transform(X_va)
global_shap = {}
for k, f in enumerate(FEATURES):
    x, s = imp_va[:, k], sv[:, k]
    d = float(np.sign(np.corrcoef(x, s)[0, 1])) if np.std(x) > 0 and np.std(s) > 0 else 0.0
    global_shap[f] = {"mean_abs": float(np.abs(s).mean()), "direction": d}
ranges = {f: {"min": float(X_tr[f].min()), "p01": float(X_tr[f].quantile(.01)), "median": float(X_tr[f].median()),
              "p99": float(X_tr[f].quantile(.99)), "max": float(X_tr[f].max())} for f in FEATURES}
res_df = pd.DataFrame(results)
metrics = (res_df[res_df["attempt"] == FINAL_NAME].set_index("set")[["PR-AUC", "ROC-AUC", "F1", "Precision", "Recall"]]
           .round(4).to_dict(orient="index"))

artifact = {"pipeline": FINAL_PIPE, "threshold": float(FINAL_THR), "features": list(FEATURES),
            "feature_groups": dict(FEATURE_GROUPS), "model_name": FINAL_NAME,
            "shap_background": np.asarray(bg), "lime_train": FINAL_PIPE.named_steps["impute"].transform(X_tr),
            "global_shap": global_shap, "ranges": ranges, "train_years": (2003, 2019), "seed": SEED,
            "metrics": metrics, "versions": {"sklearn": sklearn.__version__, "shap": shap.__version__}}
joblib.dump(artifact, "/kaggle/working/podium_model.joblib")
print("saved:", FINAL_NAME, "threshold", FINAL_THR, "| sklearn", sklearn.__version__, "| metrics", metrics)

# Optional cross-check file: the notebook's own feature rows, so Milestone 3 can prove that
# f1_predict/features.py reproduces them exactly (scripts/rebuild_m1_model.py --check-against).
model_df.to_csv("/kaggle/working/m1_model_df.csv", index=False)
