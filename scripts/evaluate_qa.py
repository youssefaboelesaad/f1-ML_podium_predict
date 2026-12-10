"""Question-answering evaluation + error analysis (Member 2: QA test set and error analysis).

Runs every item of data/qa_test_set.csv through the real pipeline (Member 1's NLU with a session
per conversation, then the retrieval layer) and checks each stage:

  intent   NLU status and intent as expected (clarify / out_of_scope / prediction included)
  entity   the extracted parameters match the expected ones
  query    the router picked the expected template AND its rows equal the GOLD rows
  (answer) optional: with --answers (Member 3's model outputs) the answer is checked against the rows:
           'model misread the rows' = none of the retrieved values appears in the answer;
           'hallucination' = the answer contains a number or a driver name that is not in the context.

Gold facts are the rows the CORRECT template returns at evaluation time (run with the expected
parameters), not hand-written numbers.  A failure is assigned to the first stage that went wrong.

    python scripts/evaluate_qa.py --data-dir $F1_DATA_DIR --mode rule              # Neo4j (config.txt / env)
    python scripts/evaluate_qa.py --data-dir $F1_DATA_DIR --backend falkor         # offline graph
    python scripts/evaluate_qa.py ... --answers reports/llm_answers.csv            # id,model,answer
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict

import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from f1_graph.retriever import Retriever, params_from_nlu  # noqa: E402
from f1_nlu.cache import Session  # noqa: E402
from f1_nlu.gazetteer import Gazetteer  # noqa: E402
from f1_nlu.pipeline import NLUPipeline  # noqa: E402

ROUTER_PARAMS = {"limit", "min_entries", "y1", "y2"}        # chosen by the router, not by the NLU


def make_executor(backend: str, data_dir: str):
    if backend == "falkor":
        from falkor_kg import build_falkor_kg
        return build_falkor_kg(data_dir, os.environ.get("F1_FALKOR_DB", "/tmp/f1kg.db"))
    from f1_graph.executor import Neo4jExecutor
    return Neo4jExecutor()


def norm(v):
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, list):
        return [norm(x) for x in v]
    return v


def same_rows(a, b) -> bool:
    return [{k: norm(v) for k, v in r.items()} for r in a] == [{k: norm(v) for k, v in r.items()} for r in b]


def numbers_in(text: str) -> set:
    return {float(x) for x in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?", text.replace(",", ""))}


def context_numbers(rows, question) -> set:
    vals = set(numbers_in(question))
    for r in rows:
        for v in r.values():
            for x in (v if isinstance(v, list) else [v]):
                if isinstance(x, bool):
                    continue
                if isinstance(x, (int, float)):
                    vals |= {float(x), round(float(x), 1), round(float(x), 2), round(float(x) * 100, 1)}
                elif isinstance(x, str):
                    vals |= numbers_in(x)
    return vals


def check_answer(answer: str, rows, question, driver_names) -> str | None:
    """-> None (fine) | 'hallucination' | 'model misread the rows' (heuristic, review by hand)."""
    ctx_nums = context_numbers(rows, question)
    ans_nums = numbers_in(answer)
    extra = {x for x in ans_nums if x not in ctx_nums and not (1 <= x <= 3 and x.is_integer())}  # 'top 3', '1st'
    ctx_text = json.dumps(rows, ensure_ascii=False) + " " + question
    extra_names = [n for n in driver_names if n in answer and n not in ctx_text]
    if extra or extra_names:
        return "hallucination"
    if rows and not (ans_nums & ctx_nums) and not any(str(v) in answer for r in rows[:3] for v in r.values() if isinstance(v, str)):
        return "model misread the rows"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.environ.get("F1_DATA_DIR"))
    ap.add_argument("--test-set", default=os.path.join(ROOT, "data", "qa_test_set.csv"))
    ap.add_argument("--mode", default="rule", choices=["rule", "embedding"])
    ap.add_argument("--backend", default="neo4j", choices=["neo4j", "falkor"])
    ap.add_argument("--answers", help="CSV id,model,answer produced by the LLM layer")
    ap.add_argument("--out", default=os.path.join(ROOT, "reports"))
    a = ap.parse_args()
    if not a.data_dir:
        sys.exit("set --data-dir or F1_DATA_DIR")

    pipe = NLUPipeline(Gazetteer.from_csv_dir(a.data_dir), mode=a.mode)
    retr = Retriever(make_executor(a.backend, a.data_dir))
    items = pd.read_csv(a.test_set, dtype={"expected_template": str}, keep_default_na=False)

    records, sessions = [], {}
    for it in items.to_dict("records"):
        s = sessions.setdefault(it["session"], Session())
        nlu = pipe.process(it["question"], s)
        d = nlu.to_dict()
        exp = json.loads(it["expected_params"]) if it["expected_params"] else {}
        got = params_from_nlu(d)
        rr = retr.retrieve(nlu) if nlu.status == "ready" else None
        rec = {"id": it["id"], "session": it["session"], "question": it["question"], "category": it["category"],
               "expected_status": it["expected_status"], "status": nlu.status,
               "expected_intent": it["expected_intent"], "intent": nlu.intent,
               "expected_template": it["expected_template"] or "", "template": rr.template_id if rr else "",
               "retrieval_status": rr.status if rr else "", "nlu_message": nlu.message, "note": it["note"]}

        # stage 1: intent / status
        intent_ok = nlu.status == it["expected_status"] and (nlu.intent == it["expected_intent"] or it["expected_status"] == "clarify")
        # stage 2: entities (parameters the NLU is responsible for)
        if nlu.status == "prediction":
            pf = nlu.prefill or {}
            got_p = {"driver_id": (pf.get("driver") or {}).get("id"), "race_id": (pf.get("race") or {}).get("race_id")}
        else:
            got_p = got
        wrong = {k: (v, got_p.get(k)) for k, v in exp.items() if k not in ROUTER_PARAMS and norm(got_p.get(k)) != norm(v)}
        if it["expected_status"] == "ready":                     # an entity the question does not contain is also wrong
            for k in ("driver_id", "driver2_id", "constructor_id", "circuit_id", "race_id"):
                if k not in exp and got_p.get(k) is not None and not (k == "circuit_id" and "race_id" in exp):
                    wrong[k] = (None, got_p.get(k))
        entity_ok = not wrong
        rec["param_mismatch"] = json.dumps(wrong) if wrong else ""
        # stage 3: template + gold rows
        query_ok, gold = True, None
        if it["expected_template"]:
            gold = retr.run_template(it["expected_template"], dict(exp), reason="gold")
            rec["gold_status"], rec["gold_rows"] = gold.status, json.dumps(gold.rows[:5], ensure_ascii=False, default=str)
            query_ok = bool(rr) and rr.template_id == it["expected_template"] and rr.status == gold.status \
                and same_rows(rr.rows, gold.rows)
            rec["rows"] = json.dumps((rr.rows if rr else [])[:5], ensure_ascii=False, default=str)
            rec["cypher_params"] = json.dumps({k: v for k, v in (rr.params if rr else {}).items() if v is not None}, default=str)
        rec.update(intent_ok=intent_ok, entity_ok=intent_ok and entity_ok, query_ok=intent_ok and entity_ok and query_ok)
        rec["failure_stage"] = ("" if rec["query_ok"] else "intent" if not intent_ok else "entity" if not entity_ok else "query")
        rec["_rows"] = rr.rows if rr else []
        records.append(rec)

    df = pd.DataFrame(records)

    # optional stage 4: the LLM answers (Member 3)
    if a.answers:
        ans = pd.read_csv(a.answers)
        drivers = pd.read_csv(os.path.join(a.data_dir, "drivers.csv"), dtype=str, keep_default_na=False)
        names = {f"{r.forename} {r.surname}" for r in drivers.itertuples()}
        by_id = {r["id"]: r for r in records}
        out = []
        for r in ans.to_dict("records"):
            base = by_id.get(r["id"])
            if base is None:
                continue
            stage = base["failure_stage"] or check_answer(str(r["answer"]), base["_rows"], base["question"], names) or ""
            out.append({"id": r["id"], "model": r.get("model", ""), "answer": r["answer"], "failure_stage": stage})
        pd.DataFrame(out).to_csv(os.path.join(a.out, "qa_answer_checks.csv"), index=False)

    os.makedirs(a.out, exist_ok=True)
    df.drop(columns=["_rows"]).to_csv(os.path.join(a.out, "qa_results.csv"), index=False)
    n = len(df)
    summary = {"items": n, "backend": a.backend, "nlu_mode": a.mode,
               "end_to_end_correct": int(df.query_ok.sum()), "end_to_end_accuracy": round(df.query_ok.mean(), 3),
               "stage_accuracy": {"intent": round(df.intent_ok.mean(), 3), "entity": round(df.entity_ok.mean(), 3),
                                  "query": round(df.query_ok.mean(), 3)},
               "failures_by_stage": dict(Counter(df.failure_stage[df.failure_stage != ""])),
               "by_category": df.groupby("category").query_ok.agg(["sum", "count"]).astype(int).to_dict(orient="index")}
    with open(os.path.join(a.out, "qa_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    # error analysis grouped by stage
    lines = [f"# Error analysis (QA test set, {n} items, NLU mode = {a.mode}, graph = {a.backend})", "",
             f"End to end correct: **{summary['end_to_end_correct']}/{n}** ({summary['end_to_end_accuracy']:.0%}). "
             "A failure is counted at the first stage that went wrong.", "",
             "| stage | failures |", "|---|---|"]
    for st in ("intent", "entity", "query"):
        lines.append(f"| {st} | {summary['failures_by_stage'].get(st, 0)} |")
    groups = defaultdict(list)
    for r in records:
        if r["failure_stage"]:
            groups[r["failure_stage"]].append(r)
    for st, rows in groups.items():
        lines += ["", f"## {st} ({len(rows)})", ""]
        for r in rows:
            lines.append(f"- **#{r['id']}** \"{r['question']}\": expected {r['expected_status']}/{r['expected_intent']}"
                         f"/{r['expected_template'] or '-'}, got {r['status']}/{r['intent']}/{r['template'] or '-'}"
                         + (f"; params {r['param_mismatch']}" if r["param_mismatch"] else "")
                         + (f"; NLU said: \"{r['nlu_message'][:90]}\"" if r["status"] in ("clarify", "rephrase") else ""))
    with open(os.path.join(a.out, "error_analysis.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    print(json.dumps(summary, indent=2))
    print("\n".join(lines[6:]))


if __name__ == "__main__":
    main()
