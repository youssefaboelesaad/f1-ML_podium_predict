"""LLM-layer evaluation (Member 3, Section 3 + the LLM parts of Section 6).

Three steps, all cached, so a rerun never spends API quota twice:

  1. freeze    run the QA test set (data/qa_test_set.csv) through the real NLU + Neo4j retrieval ONCE and
               store every item's question, intent, entities, template, scope and rows
               (+ the probe questions of data/llm_probe_set.csv, which the graph cannot answer)
               -> reports/llm/contexts.json.  Every model then gets exactly the same context.
  2. generate  for every model x prompting style (zero / few) x task version (v1 / v2): one answer per item
               -> reports/llm/answers.csv     (answers cached in reports/llm/cache/)
  3. score     correctness, faithfulness, refusal on probes, scope, causal wording, latency, tokens
               -> metrics.csv, metrics.md (the tables for the report), llm_failures.md (examples for the
                  error analysis), qualitative_sheet.csv (40 items, 1-5 fluency for two raters),
                  llm_answers.csv (id,model,answer for scripts/evaluate_qa.py --answers)
     --explanations adds the prediction-explanation cases (explanation fidelity per model).

Typical night (Groq free tier: 8K tokens/min and 200K tokens/day per model):
    python scripts/evaluate_llm.py --data-dir $F1_DATA_DIR --dry-run                     # cost estimate, no calls
    python scripts/evaluate_llm.py --data-dir $F1_DATA_DIR --styles zero few --versions v1   # first run (before)
    python scripts/evaluate_llm.py --data-dir $F1_DATA_DIR --styles few --versions v2        # improved run (after)
    python scripts/evaluate_llm.py --data-dir $F1_DATA_DIR --styles zero few --versions v1 v2 --explanations --score-only
Offline check of the whole script without keys or Neo4j:  --fake --contexts tests/fixtures/llm_contexts.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from f1_llm import metrics as M  # noqa: E402
from f1_llm.answer import plain_text  # noqa: E402
from f1_llm.client import API_ERROR, LLMError, call  # noqa: E402
from f1_llm.config import MODELS, api_key, default_models  # noqa: E402
from f1_llm.prompts import assemble, build_context, entities_text, followup_note  # noqa: E402

OUT = os.path.join(ROOT, "reports", "llm")
QUAL_GROUPS = ["driver_performance", "constructor_performance", "head_to_head", "race_circuit_facts",
               "qualifying_grid", "pit_stops_strategy", "season_history", "driver_profile",
               "out_of_scope", "podium_prediction"]


# ====================================================================== 1. freeze the contexts
def make_executor(backend: str, data_dir: str):
    if backend == "falkor":
        from falkor_kg import build_falkor_kg
        return build_falkor_kg(data_dir, os.environ.get("F1_FALKOR_DB", "/tmp/f1kg.db"))
    from f1_graph.executor import Neo4jExecutor
    return Neo4jExecutor()


def _rr_dict(rr) -> dict | None:
    if rr is None:
        return None
    return {k: getattr(rr, k) for k in ("status", "intent", "template_id", "template_description", "scope",
                                        "columns", "rows", "message", "cypher", "params")}


def freeze(a) -> list[dict]:
    from f1_graph.retriever import Retriever
    from f1_nlu.cache import Session
    from f1_nlu.gazetteer import Gazetteer
    from f1_nlu.pipeline import NLUPipeline

    pipe = NLUPipeline(Gazetteer.from_csv_dir(a.data_dir), mode=a.mode)
    retr = Retriever(make_executor(a.backend, a.data_dir), with_subgraph=False)
    items, sessions, last_q = [], {}, {}
    qa = pd.read_csv(a.test_set, dtype=str, keep_default_na=False)
    for it in qa.to_dict("records"):
        s = sessions.setdefault(it["session"], Session())
        prev = last_q.get(it["session"])
        nlu = pipe.process(it["question"], s)
        d = nlu.to_dict()
        rr = retr.retrieve(nlu) if nlu.status == "ready" else None
        items.append({
            "id": str(it["id"]), "kind": "qa", "session": it["session"], "question": it["question"],
            "previous_question": prev, "category": it["category"], "expected_intent": it["expected_intent"],
            "nlu_status": nlu.status, "intent": nlu.intent, "system_message": nlu.message,
            "nlu": {k: d.get(k) for k in ("intent", "intent_source", "entities", "cache_before")} |
                   {"trace": {"pronoun_fill": (d.get("trace") or {}).get("pronoun_fill")}},
            "rr": _rr_dict(rr)})
        # the question a follow-up refers to = the last full question (not "And in 2020?" itself)
        if nlu.status == "ready" and nlu.intent_source != "cache":
            last_q[it["session"]] = it["question"]
    probes = pd.read_csv(a.probe_set, dtype=str, keep_default_na=False)
    for p in probes.to_dict("records"):
        params = json.loads(p["params"])
        rr = retr.run_template(p["template"], dict(params), reason="probe (graph cannot answer the question)")
        items.append({"id": p["id"], "kind": "probe", "session": p["id"], "question": p["question"],
                      "previous_question": None, "category": "probe", "expected_intent": "out_of_scope",
                      "nlu_status": "ready", "intent": rr.intent, "system_message": "",
                      "nlu": {"intent": rr.intent, "intent_source": "classifier", "entities": {}, "cache_before": {}},
                      "entities_text": ", ".join(f"{k} = {v}" for k, v in params.items() if k.endswith("_id") or k == "year"),
                      "rr": _rr_dict(rr), "note": p["note"]})
    return items


# ====================================================================== 2. generate
class Cache:
    def __init__(self, folder):
        self.folder, self.lock, self.data = folder, threading.Lock(), {}
        os.makedirs(folder, exist_ok=True)
        for f in os.listdir(folder):
            if f.endswith(".jsonl"):
                with open(os.path.join(folder, f), encoding="utf-8") as fh:
                    for line in fh:
                        try:
                            r = json.loads(line)
                            self.data[r["key"]] = r
                        except Exception:
                            pass

    @staticmethod
    def key(model_id, messages):
        return hashlib.sha1(json.dumps([model_id, messages], ensure_ascii=False).encode()).hexdigest()

    def get(self, k):
        return self.data.get(k)

    def put(self, model, r):
        with self.lock:
            old = self.data.get(r["key"])
            if r.get("error") and (old is None or not old.get("error")) and r.get("score_only"):
                return                                      # a cache miss in --score-only is not stored
            if r.get("error") and old and not old.get("error"):
                return                                      # never replace a good answer by a failure
            self.data[r["key"]] = r
            with open(os.path.join(self.folder, f"{model}.jsonl"), "a", encoding="utf-8") as fh:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def fake_call(model_key: str, messages) -> SimpleNamespace:
    """Offline stand-in: reads the Results table of the prompt back as a sentence (tests the plumbing only)."""
    user = messages[-1]["content"]
    block = user.split("### Context")[-1] if "### Context" in user else user
    m = re.search(r"Results \(.*?\):\n(.*?)\n(.*?)(?:\n\n|\n###|$)", block, re.S)
    if "Results" not in block or not m:
        text = "The model gives a probability; the data does not include more detail."
    else:
        cols = m.group(1).split(" | ")
        first = m.group(2).split("\n")[0].split(" | ")
        text = "According to the knowledge graph, " + ", ".join(f"{c.replace('_', ' ')} {v}" for c, v in zip(cols, first)) + "."
    return SimpleNamespace(text=text, latency_ms=1.0, tokens_in=sum(len(x["content"]) for x in messages) // 4,
                           tokens_out=len(text) // 4)


def generate_one(model, messages, cache: Cache, fake: bool, max_tokens=700) -> dict:
    spec = MODELS[model]
    k = Cache.key(spec.model_id + ("#fake" if fake else ""), messages)
    hit = cache.get(k)
    if hit and not hit.get("error"):
        return hit | {"cached": True}
    try:
        r = fake_call(model, messages) if fake else call(model, messages, max_tokens=max_tokens)
        rec = {"key": k, "model": model, "text": r.text, "latency_ms": r.latency_ms, "tokens_in": r.tokens_in,
               "tokens_out": r.tokens_out, "error": None, "error_detail": None}
    except LLMError as e:
        rec = {"key": k, "model": model, "text": "", "latency_ms": None, "tokens_in": None, "tokens_out": None,
               "error": API_ERROR, "error_detail": str(e), "score_only": "--score-only" in str(e)}
    cache.put(model, rec)
    return rec | {"cached": False}


def frozen_rr(it):
    return SimpleNamespace(**it["rr"]) if it.get("rr") else None


def item_prompt(it, style, version) -> dict:
    rr = it["rr"]
    ents = it.get("entities_text") or entities_text(it["nlu"].get("entities"))
    ctx = build_context(it["question"], it["intent"] or rr.get("intent"), ents, rr["scope"], rr["columns"], rr["rows"],
                        followup=followup_note(it["nlu"], it.get("previous_question")), template=rr["template_id"],
                        template_description=rr["template_description"])
    return assemble(ctx, style, version)


def direct_reading(rr: dict) -> str:
    lines = ["; ".join(f"{k.replace('_', ' ')}: {v}" for k, v in r.items() if v is not None) for r in rr["rows"][:10]]
    return "From the knowledge graph:\n- " + "\n- ".join(lines)


def run_generation(items, models, styles, versions, cache, fake) -> list[dict]:
    llm_items = [it for it in items if it.get("rr") and it["rr"]["status"] == "ok"]
    jobs = defaultdict(list)
    for m in models:
        for st in styles:
            for v in versions:
                for it in llm_items:
                    jobs[m].append((it, st, v))
    out, lock = [], threading.Lock()

    def worker(m):
        done = 0
        for it, st, v in jobs[m]:
            p = item_prompt(it, st, v)
            r = generate_one(m, p["messages"], cache, fake)
            ans = plain_text(r["text"]) if not r["error"] else direct_reading(it["rr"])
            with lock:
                out.append({"id": it["id"], "kind": it["kind"], "model": m, "model_id": MODELS[m].model_id,
                            "style": st, "version": v, "question": it["question"], "intent": it["intent"],
                            "template": it["rr"]["template_id"], "answer": ans,
                            "source": "fallback" if r["error"] else "llm", "error": r["error"],
                            "error_detail": r["error_detail"], "latency_ms": r["latency_ms"],
                            "tokens_in": r["tokens_in"], "tokens_out": r["tokens_out"], "cached": r["cached"],
                            "prompt_tokens_est": len(p["text"]) // 4})
            done += 1
            if done % 10 == 0 or done == len(jobs[m]):
                print(f"  {m}: {done}/{len(jobs[m])}", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, len(models))) as pool:
        list(pool.map(worker, models))
    return out


# ====================================================================== 3. score
def known_names(data_dir) -> list[str]:
    names = set()
    if data_dir and os.path.exists(os.path.join(data_dir, "drivers.csv")):
        d = pd.read_csv(os.path.join(data_dir, "drivers.csv"), dtype=str, keep_default_na=False)
        names |= {f"{r.forename} {r.surname}" for r in d.itertuples()}
        c = pd.read_csv(os.path.join(data_dir, "constructors.csv"), dtype=str, keep_default_na=False)
        names |= {n for n in c["name"] if len(n) >= 5}
    return sorted(names)


def score(items, answers, names) -> pd.DataFrame:
    by_id = {it["id"]: it for it in items}
    rows = []
    for a in answers:
        it = by_id[a["id"]]
        rr = it["rr"]
        fact_q = f"{it['previous_question']} {it['question']}" if it.get("previous_question") and \
            it["nlu"].get("intent_source") == "cache" else it["question"]
        extra = f"{rr['scope']} {it.get('entities_text') or entities_text(it['nlu'].get('entities'))} {it.get('previous_question') or ''}"
        rec = dict(a)
        if a["source"] != "llm":
            rec.update(correct=None, faithful=None, refused=None, scope=None, causal=None)
        elif it["kind"] == "probe":
            uns = M.unsupported(a["answer"], rr["rows"], it["question"], extra, names)
            ref = M.refused(a["answer"])
            # a refusal may still read out the facts that ARE there (like the few-shot example); it must not
            # answer the unanswerable part, which shows up as a number not in the rows
            rec.update(correct=None, refused=ref, faithful=uns["faithful"], extra_numbers=uns["extra_numbers"],
                       extra_names=uns["extra_names"], scope=M.scope_mentioned(a["answer"]),
                       causal=bool(M.causal_flags(a["answer"])))
        else:
            cor = M.correctness(a["answer"], fact_q, rr["columns"], rr["rows"])
            uns = M.unsupported(a["answer"], rr["rows"], it["question"], extra, names)
            rec.update(correct=cor["correct"], n_facts=cor["n_facts"],
                       missing=[f"{f['col']}={f['value']}" for f in cor["missing"]],
                       faithful=uns["faithful"], extra_numbers=uns["extra_numbers"], extra_names=uns["extra_names"],
                       # a false refusal = declines AND misses the facts (a correct answer that also names a
                       # missing detail is not a refusal)
                       refused=M.refused(a["answer"]) and not cor["correct"], scope=M.scope_mentioned(a["answer"]),
                       causal=bool(M.causal_flags(a["answer"])))
        rows.append(rec)
    return pd.DataFrame(rows)


def _pct(x):
    return "-" if x is None or pd.isna(x) else f"{x:.0%}"


def _mean(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    return None if s.empty else round(float(s.mean()), 1)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (m, st, v), g in df.groupby(["model", "style", "version"], sort=False):
        qa, pr = g[g.kind == "qa"], g[g.kind == "probe"]
        qa_llm, pr_llm = qa[qa.source == "llm"], pr[pr.source == "llm"]
        ok = g[g.source == "llm"]
        out.append({
            "model": m, "style": st, "version": v, "qa_items": len(qa), "probe_items": len(pr),
            "correctness": qa_llm.correct.astype(float).mean() if len(qa_llm) else None,
            "faithfulness": qa_llm.faithful.astype(float).mean() if len(qa_llm) else None,
            "refusal_on_probes": pr_llm.refused.astype(float).mean() if len(pr_llm) else None,
            "probe_no_invention": pr_llm.faithful.astype(float).mean() if len(pr_llm) else None,
            "false_refusal_on_qa": qa_llm.refused.astype(float).mean() if len(qa_llm) else None,
            "scope_stated": qa_llm.scope.astype(float).mean() if len(qa_llm) else None,
            "causal_wording": ok.causal.astype(float).mean() if len(ok) else None,
            "api_errors": int((g.source == "fallback").sum()),
            "mean_latency_ms": _mean(ok.latency_ms), "mean_tokens_in": _mean(ok.tokens_in),
            "mean_tokens_out": _mean(ok.tokens_out)})
    t = pd.DataFrame(out)
    if len(t):
        order = {m: i for i, m in enumerate(dict.fromkeys(df.model))}
        t = t.assign(_m=t.model.map(order), _s=t["style"].map({"zero": 0, "few": 1}))
        t = t.sort_values(["_m", "version", "_s"]).drop(columns=["_m", "_s"]).reset_index(drop=True)
    return t


def system_level(items) -> dict:
    qa = [it for it in items if it["kind"] == "qa"]
    oos = [it for it in qa if it["expected_intent"] == "out_of_scope"]
    empty = [it for it in qa if it["category"] == "empty"]
    return {"oos_items": len(oos), "oos_refused_without_llm": sum(it["nlu_status"] == "out_of_scope" for it in oos),
            "empty_items": len(empty),
            "empty_answered_no_data_without_llm": sum(bool(it["rr"]) and it["rr"]["status"] == "empty" for it in empty),
            "qa_items_sent_to_llm": sum(bool(it["rr"]) and it["rr"]["status"] == "ok" for it in qa)}


# ====================================================================== explanations (Section 4 / explanation fidelity)
def run_explanations(a, models, cache, fake) -> pd.DataFrame:
    from f1_graph.retriever import Retriever
    from f1_predict.explain import causal_flags, explain, explanation_fidelity, pre_race_facts
    from f1_predict.predictor import PodiumPredictor

    pred = PodiumPredictor.from_paths(a.model, a.data_dir)
    retr = Retriever(make_executor(a.backend, a.data_dir), with_subgraph=False)
    rows = []
    for c in pd.read_csv(a.cases, dtype=str, keep_default_na=False).to_dict("records"):
        overrides = json.loads(c["overrides"] or "{}")
        if c["mode"] == "manual":
            form = pred.empty_form()
            form.inputs.update(overrides)
            form.source.update({k: "user" for k in overrides})
        else:
            row = pred.row_for(int(c["race_id"]), int(c["driver_id"]))
            form = pred.prefill({"driver": {"id": int(c["driver_id"]), "name": None},
                                 "race": {"race_id": int(c["race_id"]), "exists": row is not None},
                                 "features": overrides if c["mode"] == "chat" else {}})
        out = pred.predict(form.inputs, form=form, lime=False)
        if not out.ok:
            continue
        facts = pre_race_facts(retr, out.context)
        for m in models:
            stats = {}

            def fn(prompt_text, m=m, stats=stats):
                r = generate_one(m, [{"role": "user", "content": prompt_text}], cache, fake, max_tokens=900)
                stats.update(r)
                if r["error"]:
                    raise LLMError(r["error_detail"])
                return r["text"]

            ex = explain(out, facts, pred.art["global_shap"], fn)
            fid = explanation_fidelity(ex["text"], out)
            rows.append({"case": c["case_id"], "note": c["note"], "model": m, "driver": out.context.get("driver"),
                         "race": out.context.get("race"), "probability": round(out.probability, 3),
                         "predicted_podium": out.predicted_podium, "actual_finish": out.context.get("actual_finish"),
                         "explanation": ex["text"], "source": ex["source"], "error": ex.get("error"),
                         "top3": fid["top_k"], "mentioned": fid["mentioned"], "recall_at_3": fid["recall_at_k"],
                         "outside_top6": fid["outside_top6"], "causal_flags": causal_flags(ex["text"]),
                         "latency_ms": stats.get("latency_ms"), "tokens_in": stats.get("tokens_in"),
                         "tokens_out": stats.get("tokens_out")})
    return pd.DataFrame(rows)


# ====================================================================== report files
def qualitative_sheet(items, df, ex_df, deploy_style, deploy_version, per_group=4) -> pd.DataFrame:
    dep = df[(df["style"] == deploy_style) & (df["version"] == deploy_version) & (df.source == "llm")]
    by_id = {it["id"]: it for it in items}
    chosen = []
    for grp in QUAL_GROUPS[:8]:
        cands = [it for it in items if it["kind"] == "qa" and it["intent"] == grp and it["rr"]
                 and it["rr"]["status"] == "ok" and it["id"] in set(dep.id)]
        cands.sort(key=lambda it: (it["category"] != "normal", int(re.sub(r"\D", "", it["id"]) or 0)))
        picked, seen_t = [], set()
        for it in cands:                                       # prefer different templates
            if it["rr"]["template_id"] not in seen_t:
                picked.append(it)
                seen_t.add(it["rr"]["template_id"])
        picked += [it for it in cands if it not in picked]
        chosen += [(grp, it["id"]) for it in picked[:per_group]]
        if len(picked) < per_group:
            print(f"! qualitative sheet: only {len(picked)} answered items for {grp}")
    probes = [it for it in items if it["kind"] == "probe" and it["id"] in set(dep.id)][:per_group]
    chosen += [("out_of_scope", it["id"]) for it in probes]
    rows = []
    n = 0
    for grp, iid in chosen:
        n += 1
        for r in dep[dep.id == iid].itertuples():
            rows.append({"item": n, "intent": grp, "question": by_id[iid]["question"], "model": r.model,
                         "answer": r.answer, "causal_flag_auto": bool(r.causal), "fluency_rater1": "",
                         "fluency_rater2": "", "causal_rater1": "", "causal_rater2": ""})
    if ex_df is not None and len(ex_df):
        for case in list(dict.fromkeys(ex_df.case))[:per_group]:
            n += 1
            for r in ex_df[ex_df.case == case].itertuples():
                rows.append({"item": n, "intent": "podium_prediction", "question": f"Predict {r.driver}, {r.race}",
                             "model": r.model, "answer": r.explanation, "causal_flag_auto": bool(r.causal_flags),
                             "fluency_rater1": "", "fluency_rater2": "", "causal_rater1": "", "causal_rater2": ""})
    else:
        print("! qualitative sheet: run with --explanations to add the 4 podium_prediction items")
    return pd.DataFrame(rows)


def write_reports(items, df, summ, ex_df, sysl, a):
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, "answers.csv"), index=False)
    summ.to_csv(os.path.join(a.out, "metrics.csv"), index=False)
    dep = df[(df["style"] == a.deploy_style) & (df["version"] == a.deploy_version) & (df.kind == "qa")]
    dep[["id", "model", "answer"]].to_csv(os.path.join(a.out, "llm_answers.csv"), index=False)

    cols = ["model", "style", "version", "correctness", "faithfulness", "false_refusal_on_qa", "refusal_on_probes",
            "probe_no_invention", "scope_stated", "causal_wording", "api_errors", "mean_latency_ms", "mean_tokens_in", "mean_tokens_out"]
    pct_cols = {"correctness", "faithfulness", "false_refusal_on_qa", "refusal_on_probes", "probe_no_invention",
                "scope_stated", "causal_wording"}

    def table(t):
        lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for r in t.to_dict("records"):
            lines.append("| " + " | ".join(_pct(r[c]) if c in pct_cols else str(r[c] if r[c] is not None else "-")
                                           for c in cols) + " |")
        return lines

    n_qa = summ.qa_items.max() if len(summ) else 0
    n_pr = summ.probe_items.max() if len(summ) else 0
    md = ["# LLM comparison (Member 3)", "",
          f"Same prompts and the same retrieved rows for every model: {n_qa} QA items whose retrieval returned rows "
          f"+ {n_pr} probe questions the graph cannot answer. temperature = 0.", "",
          "Metrics: **correctness** = every key fact of the rows (names + the figure asked for) is in the answer; "
          "**faithfulness** = no number or driver/team name that is not in the context; **false refusal on QA** = "
          "declines ('the data does not include it', 'I don't see a question') and misses the facts although the rows answer the question (lower is better); **refusal on probes** = says "
          "the data does not cover it; **probe no invention** = no invented number on the probes; "
          "**scope stated** = says what the figures cover; **causal wording** = flagged phrases.", "",
          "## All runs", ""] + table(summ)

    for st_a, st_b in (("zero", "few"),):
        both = summ[summ["style"].isin([st_a, st_b])]
        if both["style"].nunique() == 2:
            md += ["", "## Zero-shot vs few-shot (same models, same rows)", ""]
            lines = ["| model | version | metric | zero-shot | few-shot | change |", "|---|---|---|---|---|---|"]
            for (m, v), g in both.groupby(["model", "version"], sort=False):
                z, f = g[g["style"] == "zero"], g[g["style"] == "few"]
                if len(z) and len(f):
                    for met in ("correctness", "faithfulness", "false_refusal_on_qa", "refusal_on_probes", "scope_stated"):
                        zv, fv = z.iloc[0][met], f.iloc[0][met]
                        ch = "-" if zv is None or fv is None or pd.isna(zv) or pd.isna(fv) else f"{(fv - zv) * 100:+.0f} pts"
                        lines.append(f"| {m} | {v} | {met} | {_pct(zv)} | {_pct(fv)} | {ch} |")
                    lines.append(f"| {m} | {v} | mean tokens in | {z.iloc[0]['mean_tokens_in']} | {f.iloc[0]['mean_tokens_in']} | |")
            md += lines
    if summ["version"].nunique() >= 2:
        md += ["", "## Before and after (task v1 -> v2, same models, same rows)", ""]
        lines = ["| model | style | metric | v1 (before) | v2 (after) | change |", "|---|---|---|---|---|---|"]
        for (m, st), g in summ.groupby(["model", "style"], sort=False):
            b, af = g[g["version"] == "v1"], g[g["version"] == "v2"]
            if len(b) and len(af):
                for met in ("correctness", "faithfulness", "false_refusal_on_qa", "refusal_on_probes", "scope_stated"):
                    bv, avv = b.iloc[0][met], af.iloc[0][met]
                    ch = "-" if bv is None or avv is None or pd.isna(bv) or pd.isna(avv) else f"{(avv - bv) * 100:+.0f} pts"
                    lines.append(f"| {m} | {st} | {met} | {_pct(bv)} | {_pct(avv)} | {ch} |")
        md += lines
    md += ["", "## Handled before the language model (same for every model)", "",
           f"- Out-of-scope questions refused by the NLU, no retrieval, no LLM: "
           f"{sysl['oos_refused_without_llm']}/{sysl['oos_items']}",
           f"- Empty results answered with \"The knowledge graph has no data ...\", no LLM call: "
           f"{sysl['empty_answered_no_data_without_llm']}/{sysl['empty_items']}",
           f"- QA items sent to the language model: {sysl['qa_items_sent_to_llm']}"]
    if ex_df is not None and len(ex_df):
        md += ["", "## Prediction explanations (explanation fidelity)", "",
               "recall@3 = share of the 3 strongest local SHAP contributions that the explanation names; "
               "outside top 6 = features named that are not among the 6 strongest; causal = flagged phrases.", "",
               "| model | cases | mean recall@3 | answers naming a feature outside the top 6 | answers with causal wording | api errors | mean latency ms | mean tokens in | mean tokens out |",
               "|---|---|---|---|---|---|---|---|---|"]
        for m, g in ex_df.groupby("model", sort=False):
            ok = g[g.source == "llm"]
            md.append(f"| {m} | {len(g)} | {ok.recall_at_3.mean():.2f} | {sum(bool(x) for x in ok.outside_top6)} | "
                      f"{sum(bool(x) for x in ok.causal_flags)} | {int((g.source != 'llm').sum())} | "
                      f"{_mean(ok.latency_ms)} | {_mean(ok.tokens_in)} | {_mean(ok.tokens_out)} |")
        ex_df.to_csv(os.path.join(a.out, "explanations.csv"), index=False)
    with open(os.path.join(a.out, "metrics.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")

    # failures for the error analysis (stages: "model misread the rows", "hallucination")
    fl = ["# LLM failures (deployed prompt: style=%s, version=%s)" % (a.deploy_style, a.deploy_version), "",
          "Automatic flags, check each one by hand. 'misread' = a key fact of the rows is missing or wrong; "
          "'hallucination' = a number or a name that is not in the context; 'probe' = the model answered a "
          "question the data cannot answer.", ""]
    d = df[(df["style"] == a.deploy_style) & (df["version"] == a.deploy_version) & (df.source == "llm")]
    for title, mask in (("Refused although the rows answer it", (d.kind == "qa") & (d.refused == True)),  # noqa: E712
                        ("Hallucination", (d.kind == "qa") & (d.faithful == False)),          # noqa: E712
                        ("Model misread the rows", (d.kind == "qa") & (d.correct == False) & (d.faithful != False)),  # noqa: E712
                        ("Probe answered instead of declined", (d.kind == "probe") & ((d.refused == False) | (d.faithful == False)))):  # noqa: E712
        sub = d[mask]
        fl += [f"## {title} ({len(sub)})", ""]
        for r in sub.itertuples():
            why = []
            if isinstance(getattr(r, "missing", None), list) and r.missing:
                why.append(f"missing {', '.join(r.missing)}")
            if isinstance(getattr(r, "extra_numbers", None), list) and r.extra_numbers:
                why.append(f"numbers not in context {r.extra_numbers}")
            if isinstance(getattr(r, "extra_names", None), list) and r.extra_names:
                why.append(f"names not in context {r.extra_names}")
            fl.append(f"- **#{r.id} {r.model}** \"{r.question}\" -> {r.answer!r}" + (f"  ({'; '.join(why)})" if why else ""))
        fl.append("")
    with open(os.path.join(a.out, "llm_failures.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(fl))

    qs = qualitative_sheet(items, df, ex_df, a.deploy_style, a.deploy_version)
    qs.to_csv(os.path.join(a.out, "qualitative_sheet.csv"), index=False)
    print(f"\n=== Qualitative sheet: {qs['item'].nunique() if len(qs) else 0} items x models "
          f"({len(qs)} answers). Raters fill fluency 1-5 and causal yes/no in qualitative_sheet.csv ===")
    for r in qs.itertuples():
        print(f"[{r.item:02d}] {r.intent} | {r.model} | Q: {r.question}\n     A: {r.answer}\n     auto causal flag: {r.causal_flag_auto}")
    print("\n" + "\n".join(md))


# ====================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=os.environ.get("F1_DATA_DIR"))
    ap.add_argument("--test-set", default=os.path.join(ROOT, "data", "qa_test_set.csv"))
    ap.add_argument("--probe-set", default=os.path.join(ROOT, "data", "llm_probe_set.csv"))
    ap.add_argument("--cases", default=os.path.join(ROOT, "data", "explanation_cases.csv"))
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "podium_model.joblib"), help="podium model file")
    ap.add_argument("--mode", default="embedding", choices=["rule", "embedding"], help="NLU mode used to freeze")
    ap.add_argument("--backend", default="neo4j", choices=["neo4j", "falkor"])
    ap.add_argument("--contexts", default=None, help="contexts.json to use (default reports/llm/contexts.json)")
    ap.add_argument("--refreeze", action="store_true", help="rebuild contexts.json from NLU + graph")
    ap.add_argument("--models", nargs="+", default=None, help=f"default: {' '.join(default_models())}")
    ap.add_argument("--styles", nargs="+", default=["zero", "few"], choices=["zero", "few"])
    ap.add_argument("--versions", nargs="+", default=["v1"], choices=["v1", "v2"])
    ap.add_argument("--deploy-style", default="few")
    ap.add_argument("--deploy-version", default="v2")
    ap.add_argument("--explanations", action="store_true", help="also run the prediction-explanation cases")
    ap.add_argument("--ids", nargs="+", help="only these item ids (quick test)")
    ap.add_argument("--dry-run", action="store_true", help="print the number of calls and tokens, call nothing")
    ap.add_argument("--score-only", action="store_true", help="use cached answers only, never call a model")
    ap.add_argument("--fake", action="store_true", help="offline stand-in model (plumbing test, not a result)")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    models = a.models or default_models()
    for m in models:
        if m not in MODELS:
            sys.exit(f"unknown model {m}; known: {', '.join(MODELS)}")
        if not a.fake and not a.dry_run and not api_key(MODELS[m]):
            print(f"! no key for {m} ({MODELS[m].key_env}): its answers will be the fallback + '{API_ERROR}'")

    os.makedirs(a.out, exist_ok=True)
    ctx_path = a.contexts or os.path.join(a.out, "contexts.json")
    if a.refreeze or not os.path.exists(ctx_path):
        if not a.data_dir:
            sys.exit("set --data-dir or F1_DATA_DIR to build the contexts")
        print("freezing contexts (NLU + graph) ...")
        items = freeze(a)
        with open(ctx_path, "w", encoding="utf-8") as fh:
            json.dump(items, fh, ensure_ascii=False, indent=1, default=str)
    with open(ctx_path, encoding="utf-8") as fh:
        items = json.load(fh)
    topic = {}                                                   # older contexts files: same rule as freeze()
    for it in items:
        if it["kind"] != "qa":
            continue
        if it["nlu"].get("intent_source") == "cache" or it["category"] in ("follow-up", "clarification"):
            it["previous_question"] = topic.get(it["session"], it.get("previous_question"))
        elif it["nlu_status"] == "ready":
            topic[it["session"]] = it["question"]
    if a.ids:
        items = [it for it in items if it["id"] in set(a.ids)]
    llm_items = [it for it in items if it.get("rr") and it["rr"]["status"] == "ok"]
    print(f"{len(items)} items, {len(llm_items)} go to the language model")

    if a.dry_run:
        print(f"\n{'model':<16}{'calls':>7}{'~tokens in':>12}{'~tokens/day limit share':>26}")
        for m in models:
            calls, toks = 0, 0
            for st in a.styles:
                for v in a.versions:
                    for it in llm_items:
                        calls += 1
                        toks += len(item_prompt(it, st, v)["text"]) // 4 + 250
            print(f"{m:<16}{calls:>7}{toks:>12}{toks / 200000:>25.0%}")
        print("(Groq free tier: 200K tokens/day and 8K tokens/minute per model; answers are cached, so a rerun is free.)")
        it = llm_items[0]
        print("\nExample prompt:\n" + item_prompt(it, a.styles[-1], a.versions[-1])["text"])
        return

    cache = Cache(os.path.join(a.out, "cache"))
    if a.score_only:
        global call  # noqa: PLW0603
        def no_call(*_a, **_k):                                    # noqa: E306
            raise LLMError("--score-only: answer not in the cache")
        call = no_call                                             # noqa: F811
    t0 = time.time()
    answers = run_generation(items, models, a.styles, a.versions, cache, a.fake)
    print(f"generation done in {time.time() - t0:.0f}s")
    ex_df = run_explanations(a, models, cache, a.fake) if a.explanations else None
    names = known_names(a.data_dir)
    if not names:
        print("! no drivers.csv (F1_DATA_DIR): faithfulness checks invented numbers only, not invented names")
    df = score(items, answers, names)
    summ = summarize(df)
    write_reports(items, df, summ, ex_df, system_level(items), a)
    print(f"\nreports -> {a.out}")


if __name__ == "__main__":
    main()
