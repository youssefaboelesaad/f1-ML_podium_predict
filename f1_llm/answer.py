"""The LLM layer used by the app (Section 3): grounded answers, the two-model comparison, the prediction
explanation, and the turn log.

    from f1_llm.answer import grounded_answer, compare_answers, make_llm_fn, turn_record
    rec = grounded_answer(question, nlu, rr, "gpt-oss-120b", previous_question=last_in_domain_question)
    a, b = compare_answers(question, nlu, rr, "gpt-oss-120b", "qwen3-27b")     # side by side, in parallel

Every answer is a dict:
    answer        the text to show
    source        'llm' | 'fallback' (call failed: direct reading of the rows) | 'no_data' (retrieval empty)
    error         None, or exactly "API connection error" (the only thing the UI may say about a failure)
    error_detail  the technical reason (log only, never shown)
    model, model_id, latency_ms, tokens_in, tokens_out, prompt (persona/context/task/text), style, version

Rules this file enforces
* The model only sees the retrieved rows.  If retrieval returned nothing (status != 'ok') the model is
  NOT called and the user gets Member 2's "The knowledge graph has no data ..." message.
* If the key is missing or the call fails, the answer is rr.direct_reading() (the facts without a model)
  and error = "API connection error".
"""
from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from .client import API_ERROR, LLMError, call
from .config import MODELS
from .prompts import PROMPT_VERSION, build_grounded_prompt

DEFAULT_STYLE = "zero"           # deployed prompting style: zero-shot was the most accurate on the 9 Dec runs
                                 # (gpt-oss-120b 94%); revisit after the full run (reports/llm/metrics.md)


def plain_text(text: str) -> str:
    """The task asks for plain sentences; some models still send markdown (bold, list numbers)."""
    t = re.sub(r"\*\*(.+?)\*\*|__(.+?)__", lambda m: m.group(1) or m.group(2), text or "")
    lines = [re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s+", "", ln) for ln in t.splitlines()]
    t = " ".join(ln.strip() for ln in lines if ln.strip())
    return re.sub(r"\s{2,}", " ", t).replace("\u202f", " ").strip()


def _base(model_key: str, style: str, version: str) -> dict:
    spec = MODELS.get(model_key)
    return {"model": model_key, "model_id": spec.model_id if spec else model_key, "style": style, "version": version,
            "answer": "", "source": "", "error": None, "error_detail": None, "latency_ms": None,
            "tokens_in": None, "tokens_out": None, "prompt": None}


def grounded_answer(question: str, nlu, rr, model_key: str, style: str = DEFAULT_STYLE,
                    version: str = PROMPT_VERSION, previous_question: str | None = None) -> dict:
    out = _base(model_key, style, version)
    if rr is None or rr.status != "ok":
        out.update(answer=(rr.message if rr is not None else "") or "The knowledge graph has no data for that question.",
                   source="no_data")
        return out
    prompt = build_grounded_prompt(question, nlu, rr, style=style, version=version, previous_question=previous_question)
    out["prompt"] = {k: prompt[k] for k in ("persona", "context", "task", "examples", "text")}
    t0 = time.perf_counter()
    try:
        r = call(model_key, prompt["messages"])
    except LLMError as e:
        out.update(answer=rr.direct_reading(), source="fallback", error=API_ERROR, error_detail=str(e),
                   latency_ms=round((time.perf_counter() - t0) * 1000, 1))
        return out
    out.update(answer=plain_text(r.text), source="llm", latency_ms=r.latency_ms, tokens_in=r.tokens_in, tokens_out=r.tokens_out)
    return out


def compare_answers(question: str, nlu, rr, model_a: str, model_b: str, style: str = DEFAULT_STYLE,
                    version: str = PROMPT_VERSION, previous_question: str | None = None) -> list[dict]:
    """Same question, same rows, two models (Section 3.b).  Both columns always get text."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        fa = pool.submit(grounded_answer, question, nlu, rr, model_a, style, version, previous_question)
        fb = pool.submit(grounded_answer, question, nlu, rr, model_b, style, version, previous_question)
        return [fa.result(), fb.result()]


# ------------------------------------------------------------------ prediction explanation (Section 4.c)
class LLMFunction:
    """callable(prompt_text) -> text, for f1_predict.explain.explain(pred, facts, global_shap, llm_fn).

    explain() catches the exception and shows the fallback text + "API connection error".
    After a call, `.last` holds latency and token counts for the turn log.
    """

    def __init__(self, model_key: str):
        self.model_key, self.last = model_key, None

    def __call__(self, prompt_text: str) -> str:
        self.last = None
        r = call(self.model_key, [{"role": "user", "content": prompt_text}], max_tokens=900)
        self.last = r.to_dict()
        return r.text


def make_llm_fn(model_key: str) -> LLMFunction:
    return LLMFunction(model_key)


def explain_fn(prompt_text: str) -> str:
    """For scripts/run_explanations.py --llm f1_llm.answer:explain_fn (model from F1_EXPLAIN_MODEL)."""
    return LLMFunction(os.environ.get("F1_EXPLAIN_MODEL", "gpt-oss-120b"))(prompt_text)


# ------------------------------------------------------------------ turn log (Section 3.b: log every turn)
def turn_record(message: str, nlu, rr=None, answers: list | None = None, extra: dict | None = None) -> dict:
    """Everything the brief asks to log: message, intent, entities, template, Cypher, results, prompt,
    answer, model, latency and token counts.  One record per turn; `answers` may hold 1 or 2 answers."""
    d = nlu if isinstance(nlu, dict) else nlu.to_dict()
    rec = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "message": message,
           "nlu_status": d.get("status"), "intent": d.get("intent"), "intent_source": d.get("intent_source"),
           "entities": d.get("entities"), "params": d.get("params"), "cache_after": d.get("cache_after"),
           "system_message": d.get("message")}
    if rr is not None:
        rec.update(retrieval_status=rr.status, template=rr.template_id, template_reason=rr.template_reason,
                   cypher=rr.cypher, cypher_params=rr.params, results=rr.rows, retrieval_latency_ms=rr.latency_ms,
                   retrieval_message=rr.message)
    rec["answers"] = [{k: a.get(k) for k in ("model", "model_id", "style", "version", "answer", "source", "error",
                                             "error_detail", "latency_ms", "tokens_in", "tokens_out", "prompt")}
                      for a in (answers or [])]
    rec.update(extra or {})
    return rec


def log_turn(record: dict, path: str | None = None) -> str:
    path = path or os.environ.get("F1_TURN_LOG", os.path.join(os.path.dirname(__file__), "..", "logs", "turns.jsonl"))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    return path
