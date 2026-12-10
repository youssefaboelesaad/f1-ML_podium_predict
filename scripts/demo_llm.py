"""Talk to the whole question-answering chain in a terminal: NLU -> Cypher -> two models side by side.

    python scripts/demo_llm.py --data-dir $F1_DATA_DIR                          # gpt-oss-120b vs qwen3-27b
    python scripts/demo_llm.py --data-dir $F1_DATA_DIR --a gpt-oss-20b --b gpt-oss-120b --style zero

Standalone (no Neo4j, no CSVs): replay the saved test questions with Member 2's real retrieved rows
    python scripts/demo_llm.py --fixture                 # pick a question by its id, see both models' answers

Type a question; follow-ups ("And in 2020?") use the session cache. Every turn is appended to logs/turns.jsonl.
This is the reference integration for Member 4's Streamlit app.
"""
from __future__ import annotations

import argparse
import os
import sys
import textwrap

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from f1_graph.retriever import Retriever  # noqa: E402
from f1_llm.answer import DEFAULT_STYLE, compare_answers, log_turn, turn_record  # noqa: E402
from f1_llm.config import available_models  # noqa: E402
from f1_nlu.cache import Session  # noqa: E402
from f1_nlu.gazetteer import Gazetteer  # noqa: E402
from f1_nlu.pipeline import NLUPipeline  # noqa: E402


FIXTURE = os.path.join(ROOT, "tests", "fixtures", "llm_contexts.json")


def fixture_mode(a):
    """Part 3 alone: the NLU output and the rows come from the saved reference run, only the LLM is live."""
    import json
    from f1_graph.retriever import RetrievalResult
    with open(a.contexts or FIXTURE, encoding="utf-8") as fh:
        items = {it["id"]: it for it in json.load(fh)}
    topic = {}
    for it in items.values():
        if it["kind"] == "qa" and it["category"] in ("follow-up", "clarification"):
            it["previous_question"] = topic.get(it["session"], it.get("previous_question"))
        elif it["kind"] == "qa" and it["nlu_status"] == "ready":
            topic[it["session"]] = it["question"]
    ok = [i for i, it in items.items() if it.get("rr") and it["rr"]["status"] == "ok"]
    print("Saved questions (id: question):")
    for i in ok:
        print(f"  {i:>3}: {items[i]['question']}")
    while True:
        try:
            i = input("\nid (or 'all', empty to quit)> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not i:
            break
        for iid in (ok if i == "all" else [i]):
            it = items.get(iid)
            if not it or not it.get("rr"):
                print("no such id with rows")
                continue
            r = it["rr"]
            rr = RetrievalResult(r["status"], intent=r["intent"], template_id=r["template_id"],
                                 template_description=r["template_description"], scope=r["scope"],
                                 columns=r["columns"], rows=r["rows"], message=r["message"])
            nlu = {**it["nlu"], "status": "ready", "intent": it["intent"] or r["intent"]}
            print(f"\n#{iid} Q: {it['question']}" + (f"   (follows: {it['previous_question']})" if it.get("previous_question") else ""))
            print(f"   [intent={nlu['intent']} template={rr.template_id} rows={len(rr.rows)}]")
            for ans in compare_answers(it["question"], nlu, rr, a.a, a.b, style=a.style,
                                       previous_question=it.get("previous_question")):
                tag = ans["error"] or f"{ans['latency_ms']} ms, {ans['tokens_in']} in / {ans['tokens_out']} out"
                print(f"\n[{ans['model']}] ({tag})\n" + textwrap.fill(ans["answer"], 100))
            if a.show_prompt:
                print("\n--- prompt ---\n" + ans["prompt"]["text"] if ans.get("prompt") else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", action="store_true", help="no graph, no CSVs: use the saved reference rows")
    ap.add_argument("--contexts", default=None, help="contexts file for --fixture (default tests/fixtures/llm_contexts.json)")
    ap.add_argument("--show-prompt", action="store_true")
    ap.add_argument("--data-dir", default=os.environ.get("F1_DATA_DIR"))
    ap.add_argument("--mode", default="embedding", choices=["rule", "embedding"])
    ap.add_argument("--backend", default="neo4j", choices=["neo4j", "falkor"])
    ap.add_argument("--a", default="gpt-oss-120b")
    ap.add_argument("--b", default="qwen3-27b")
    ap.add_argument("--style", default=DEFAULT_STYLE, choices=["zero", "few"])
    a = ap.parse_args()
    print("models with a key:", ", ".join(available_models()) or "none (answers will be the fallback)")
    if a.fixture:
        return fixture_mode(a)
    if not a.data_dir:
        sys.exit("set --data-dir or F1_DATA_DIR (or use --fixture to test Part 3 alone)")
    pipe = NLUPipeline(Gazetteer.from_csv_dir(a.data_dir), mode=a.mode)
    if a.backend == "falkor":
        from falkor_kg import build_falkor_kg
        ex = build_falkor_kg(a.data_dir, os.environ.get("F1_FALKOR_DB", "/tmp/f1kg.db"))
    else:
        from f1_graph.executor import Neo4jExecutor
        ex = Neo4jExecutor()
    retr, session, prev = Retriever(ex, with_subgraph=False), Session(), None
    while True:
        try:
            q = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q in ("", "quit", "exit"):
            break
        nlu = pipe.process(q, session)
        print(f"   [intent={nlu.intent} status={nlu.status} cache={session.snapshot()}]")
        if nlu.status != "ready":
            print("bot>", nlu.message or "(prediction view: see f1_predict)")
            log_turn(turn_record(q, nlu))
            continue
        rr = retr.retrieve(nlu)
        print(f"   [template={rr.template_id} rows={len(rr.rows)} status={rr.status}]")
        answers = compare_answers(q, nlu, rr, a.a, a.b, style=a.style, previous_question=prev)
        for ans in answers:
            tag = ans["error"] or f"{ans['latency_ms']} ms, {ans['tokens_in']} in / {ans['tokens_out']} out"
            print(f"\n[{ans['model']}] ({tag})\n" + textwrap.fill(ans["answer"], 100))
        log_turn(turn_record(q, nlu, rr, answers))
        if nlu.intent_source != "cache":          # a follow-up refers to the last FULL question
            prev = q


if __name__ == "__main__":
    main()
