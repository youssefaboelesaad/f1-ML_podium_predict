"""Build the 'question types and examples' table for the report (Section 6).

For every template: intent, what it answers, the entities it needs, the path it walks, one example
question, and the first row the template returns for that example (run through the real NLU and
retriever).  Writes reports/intent_table.md and reports/intent_table.csv.

    python scripts/intent_table.py --data-dir $F1_DATA_DIR [--backend falkor]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from f1_graph.retriever import Retriever  # noqa: E402
from f1_graph.templates import T  # noqa: E402
from f1_nlu.cache import Session  # noqa: E402
from f1_nlu.gazetteer import Gazetteer  # noqa: E402
from f1_nlu.pipeline import NLUPipeline  # noqa: E402

FACT_PARAMS = {"driver_id": 846, "circuit_id": 79, "constructor_id": 1, "year": 2024, "cutoff_date": "2024-05-05"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.environ.get("F1_DATA_DIR"))
    ap.add_argument("--backend", default="neo4j", choices=["neo4j", "falkor"])
    ap.add_argument("--mode", default="rule")
    ap.add_argument("--out", default=os.path.join(ROOT, "reports"))
    a = ap.parse_args()
    if a.backend == "falkor":
        from falkor_kg import build_falkor_kg
        ex = build_falkor_kg(a.data_dir, os.environ.get("F1_FALKOR_DB", "/tmp/f1kg.db"))
    else:
        from f1_graph.executor import Neo4jExecutor
        ex = Neo4jExecutor()
    retr = Retriever(ex, with_subgraph=False)
    pipe = NLUPipeline(Gazetteer.from_csv_dir(a.data_dir), mode=a.mode)

    rows = []
    for t in T.values():
        if t.intent == "podium_prediction":
            rr, via = retr.run_template(t.id, dict(FACT_PARAMS)), "direct (explainer fact)"
        else:
            nlu = pipe.process(t.example, Session())
            rr = retr.retrieve(nlu)
            via = f"NLU {nlu.status}/{nlu.intent} -> {rr.template_id}"
            if rr.template_id != t.id:
                via += " (NOT this template)"
        first = rr.rows[0] if rr.rows else {}
        rows.append({"intent": t.intent, "template": t.id, "answers": t.description, "entities": " + ".join(t.requires),
                     "path": t.hops, "example": t.example, "pipeline": via, "status": rr.status,
                     "result": json.dumps(first, ensure_ascii=False, default=str)[:220]})
    df = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, "intent_table.csv"), index=False)
    md = ["# Question types (intents), templates and examples", "",
          f"{df.intent.nunique()} retrieval intents + podium_prediction + out_of_scope; {len(df)} Cypher templates.", "",
          "| intent | template | entities | path (hops) | example | result (first row) |", "|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['intent']} | `{r['template']}` | {r['entities']} | {r['path']} | {r['example']} | "
                  f"{r['status']}: {r['result'].replace('|', '/')} |")
    with open(os.path.join(a.out, "intent_table.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    print(df[["intent", "template", "status", "pipeline"]].to_string())


if __name__ == "__main__":
    main()
