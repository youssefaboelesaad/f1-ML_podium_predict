"""Run the driver-and-race explanation cases (data/explanation_cases.csv) end to end.

For each case: build the row (from the data, a chat override, or manual inputs), validate, predict
with the saved model, compute live SHAP (and LIME), fetch pre-race graph facts, build the explanation
prompt, and write the explanation.  Without an LLM (default) the deterministic fallback text is used;
Member 3 can pass a model with --llm module:function (the function takes the prompt text, returns text).

Outputs (reports/explanations/): one SHAP waterfall PNG per case, cases.json, cases.md
(probability, class, actual finish, top contributions, facts, explanation, fidelity, causal flags).

    python scripts/run_explanations.py --data-dir $F1_DATA_DIR [--backend falkor] [--llm my_llm:call]
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys

import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from f1_graph.retriever import Retriever  # noqa: E402
from f1_predict.explain import causal_flags, explain, explanation_fidelity, pre_race_facts  # noqa: E402
from f1_predict.predictor import FormState, PodiumPredictor  # noqa: E402
from f1_predict.spec import INPUT_NAMES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.environ.get("F1_DATA_DIR"))
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "podium_model.joblib"))
    ap.add_argument("--cases", default=os.path.join(ROOT, "data", "explanation_cases.csv"))
    ap.add_argument("--backend", default="neo4j", choices=["neo4j", "falkor"])
    ap.add_argument("--llm", help="module:function taking the prompt text and returning the explanation")
    ap.add_argument("--out", default=os.path.join(ROOT, "reports", "explanations"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    pred = PodiumPredictor.from_paths(a.model, a.data_dir)
    if a.backend == "falkor":
        from falkor_kg import build_falkor_kg
        ex = build_falkor_kg(a.data_dir, os.environ.get("F1_FALKOR_DB", "/tmp/f1kg.db"))
    else:
        from f1_graph.executor import Neo4jExecutor
        ex = Neo4jExecutor()
    retr = Retriever(ex)
    llm_fn = None
    if a.llm:
        mod, fn = a.llm.split(":")
        llm_fn = getattr(importlib.import_module(mod), fn)

    results, md = [], ["# Prediction explanation cases", ""]
    for c in pd.read_csv(a.cases, dtype=str, keep_default_na=False).to_dict("records"):
        overrides = json.loads(c["overrides"] or "{}")
        if c["mode"] == "manual":
            form = pred.empty_form()
            form.inputs.update(overrides)
            form.source.update({k: "user" for k in overrides})
        else:
            row = pred.row_for(int(c["race_id"]), int(c["driver_id"]))
            prefill = {"driver": {"id": int(c["driver_id"]), "name": None},
                       "race": {"race_id": int(c["race_id"]), "exists": row is not None},
                       "features": overrides if c["mode"] == "chat" else {}}
            form = pred.prefill(prefill)
        out = pred.predict(form.inputs, form=form, lime=True)
        if not out.ok:
            print(c["case_id"], "refused:", out.errors)
            results.append({"case": c["case_id"], "ok": False, "errors": out.errors})
            continue
        facts = pre_race_facts(retr, out.context)
        ex_ = explain(out, facts, pred.art["global_shap"], llm_fn)
        fig = pred.shap_figure(out)
        png = os.path.join(a.out, f"{c['case_id']}_shap.png")
        fig.savefig(png, dpi=110, bbox_inches="tight")
        fid = explanation_fidelity(ex_["text"], out)
        rec = {"case": c["case_id"], "note": c["note"], "ok": True, "context": out.context,
               "probability": out.probability, "predicted_podium": out.predicted_podium, "threshold": out.threshold,
               "feature_source": out.feature_source, "user_values": {k: v for k, v in form.source.items() if v == "user"},
               "top_up": [(x["feature"], x["pp"]) for x in out.top(+1)], "top_down": [(x["feature"], x["pp"]) for x in out.top(-1)],
               "lime_local_pred": out.lime_local_pred, "lime_top": out.lime[:5],
               "facts": [{"template": f.template_id, "row": f.rows[0]} for f in facts],
               "explanation": ex_["text"], "explanation_source": ex_["source"], "api_error": ex_.get("error"),
               "fidelity": fid, "causal_flags": causal_flags(ex_["text"]), "prompt": ex_["prompt"]["text"], "shap_png": png}
        results.append(rec)
        ctx = out.context
        md += [f"## {c['case_id']}: {c['note']}", "",
               f"- **{ctx.get('driver', 'manual input')}**, {ctx.get('race', '-')} ({ctx.get('constructor', '-')}) | "
               f"probability **{out.probability:.0%}** -> {'PODIUM' if out.predicted_podium else 'NO PODIUM'} "
               f"(threshold {out.threshold:.0%})" + (f" | actual finish P{ctx['actual_finish']}" if 'actual_finish' in ctx else ""),
               f"- pushes up: {', '.join(f'{f} (+{p:.0f} pts)' for f, p in rec['top_up'])}",
               f"- pushes down: {', '.join(f'{f} ({p:.0f} pts)' for f, p in rec['top_down'])}",
               f"- LIME local model {out.lime_local_pred:.2f} vs real {out.probability:.2f}",
               f"- facts: {'; '.join(f['template'] for f in rec['facts']) or 'none'}",
               f"- explanation ({ex_['source']}): {ex_['text']}",
               f"- fidelity recall@3 = {fid['recall_at_k']}, causal flags = {rec['causal_flags'] or 'none'}",
               f"- SHAP plot: `{os.path.basename(png)}`", ""]
        print(f"{c['case_id']}: p={out.probability:.3f} podium={out.predicted_podium} actual={ctx.get('actual_finish')} "
              f"top={rec['top_up'][:2]} fid={fid['recall_at_k']}")

    with open(os.path.join(a.out, "cases.json"), "w") as fh:
        json.dump(results, fh, indent=2, default=str)
    with open(os.path.join(a.out, "cases.md"), "w") as fh:
        fh.write("\n".join(md))
    n_pod = sum(1 for r in results if r.get("predicted_podium"))
    n_no = sum(1 for r in results if r.get("ok") and not r.get("predicted_podium"))
    print(f"{len(results)} cases: {n_pod} predicted podium, {n_no} predicted no podium -> {a.out}")


if __name__ == "__main__":
    main()
