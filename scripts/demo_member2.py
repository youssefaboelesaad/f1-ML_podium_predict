"""Terminal demo of the Member 2 part: NLU (Member 1) -> template -> Cypher -> rows / prediction + explanation.

    python scripts/demo_member2.py --data-dir $F1_DATA_DIR [--backend falkor]
Type a question; 'quit' to stop.  Shows the template, Cypher parameters, rows, subgraph statements,
or (for a prediction) the probability, the top SHAP contributions and the fallback explanation.
"""
import argparse
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from f1_graph.retriever import Retriever  # noqa: E402
from f1_nlu.cache import Session  # noqa: E402
from f1_nlu.gazetteer import Gazetteer  # noqa: E402
from f1_nlu.pipeline import NLUPipeline  # noqa: E402
from f1_predict.explain import explain, pre_race_facts  # noqa: E402
from f1_predict.predictor import PodiumPredictor  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default=os.environ.get("F1_DATA_DIR"))
ap.add_argument("--backend", default="neo4j", choices=["neo4j", "falkor"])
a = ap.parse_args()
if a.backend == "falkor":
    from falkor_kg import build_falkor_kg
    ex = build_falkor_kg(a.data_dir, os.environ.get("F1_FALKOR_DB", "/tmp/f1kg.db"))
else:
    from f1_graph.executor import Neo4jExecutor
    ex = Neo4jExecutor()
retr = Retriever(ex)
pipe = NLUPipeline(Gazetteer.from_csv_dir(a.data_dir), mode="rule")
pred = PodiumPredictor.from_paths(os.path.join(ROOT, "models", "podium_model.joblib"), a.data_dir)
s = Session()
while True:
    q = input("\nyou> ").strip()
    if q.lower() in ("quit", "exit"):
        break
    r = pipe.process(q, s)
    print(f"  NLU: {r.status} / {r.intent}   cache: {json.dumps(r.cache_after, default=str)}")
    if r.status in ("clarify", "rephrase", "out_of_scope"):
        print("  bot:", r.message)
    elif r.status == "prediction":
        form = pred.prefill(r.prefill)
        out = pred.predict(form.inputs, form=form)
        if not out.ok:
            print("  refused:", out.errors)
            continue
        print(f"  p(podium) = {out.probability:.1%} -> {'PODIUM' if out.predicted_podium else 'no podium'} "
              f"(threshold {out.threshold}); sources: {[k for k, v in form.source.items() if v != 'data']}")
        print("  bot:", explain(out, pre_race_facts(retr, out.context), pred.art["global_shap"])["text"])
    else:
        rr = retr.retrieve(r)
        print(f"  template: {rr.template_id} ({rr.template_reason})  status: {rr.status}  {rr.latency_ms} ms")
        print("  params:", {k: v for k, v in rr.params.items() if v is not None and k not in ('mech_words', 'excl_words', 'non_start_statuses')})
        print("  " + (rr.direct_reading().replace("\n", "\n  ") if rr.status == "ok" else rr.message))
        if rr.graph:
            print("  subgraph:", *rr.graph["statements"][:6], sep="\n    ")
