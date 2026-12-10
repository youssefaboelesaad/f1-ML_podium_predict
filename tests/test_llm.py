"""Member 3: LLM layer tests.  No API key, no Neo4j: a local stub speaks the OpenAI chat API."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from f1_graph.retriever import RetrievalResult  # noqa: E402
from f1_llm import answer as A  # noqa: E402
from f1_llm import client as C  # noqa: E402
from f1_llm import metrics as M  # noqa: E402
from f1_llm.config import MODELS, ModelSpec  # noqa: E402
from f1_llm.prompts import FEW_SHOT, PERSONA, build_grounded_prompt  # noqa: E402

ROWS = [{"Driver": "Sergio Pérez", "Races": 22, "Wins": 2, "Podiums": 9, "Points": 260.0}]


def rr_ok(rows=ROWS):
    return RetrievalResult("ok", intent="driver_performance", template_id="driver_summary",
                           template_description="Totals for one driver", columns=list(rows[0]), rows=rows,
                           scope="Grand Prix results only (sprints are not in the graph).")


NLU = {"status": "ready", "intent": "driver_performance", "intent_source": "cache",
       "entities": {"driver": [{"type": "driver", "name": "Sergio Pérez", "id": 815}],
                    "season": [{"type": "season", "year_from": 2023, "year_to": 2023}]},
       "cache_before": {"driver": ["Sergio Pérez"], "season": ["2021"]}, "trace": {}}


# ------------------------------------------------------------------ prompt
def test_prompt_has_three_parts_and_context_fields():
    p = build_grounded_prompt("And in 2023?", NLU, rr_ok(), style="zero", version="v2",
                              previous_question="How many podiums did Perez score in 2021?")
    assert p["persona"] == PERSONA and p["messages"][0]["content"] == PERSONA
    ctx = p["context"]
    for s in ("Question: And in 2023?", "Detected intent: driver_performance", "Extracted entities: driver = Sergio Pérez",
              "Data scope: Grand Prix results only", "Sergio Pérez | 22 | 2 | 9 | 260",
              'previous question was "How many podiums did Perez score in 2021?"', "taken from the session cache: driver = Sergio Pérez"):
        assert s in ctx, s
    assert "season = 2021" not in ctx.split("Conversation:")[1].split("\n")[0]      # replaced slot is not "reused"
    assert "Quote numbers exactly" in p["task"] and "Do not calculate" in p["task"]
    assert p["examples"] == ""


def test_few_shot_adds_examples_and_v1_is_shorter():
    few = build_grounded_prompt("q", NLU, rr_ok(), style="few", version="v1")
    assert all(ex["answer"] in few["text"] for ex in FEW_SHOT)
    assert "Do not calculate" not in few["task"]
    many = [{"Driver": f"D{i}", "Wins": i} for i in range(25)]
    p = build_grounded_prompt("q", NLU, rr_ok(many), style="zero")
    assert "25 rows, first 10 shown" in p["context"] and "D10" not in p["context"]


# ------------------------------------------------------------------ answer layer
def test_empty_retrieval_never_calls_the_model(monkeypatch):
    monkeypatch.setattr(A, "call", lambda *a, **k: pytest.fail("model must not be called"))
    rr = RetrievalResult("empty", message="The knowledge graph has no data for that question.")
    out = A.grounded_answer("Who won the 2020 German GP?", NLU, rr, "gpt-oss-120b")
    assert out["source"] == "no_data" and out["answer"].startswith("The knowledge graph has no data")


def test_failure_gives_api_connection_error_and_direct_reading(monkeypatch):
    def boom(*a, **k):
        raise C.LLMError("no API key: set GROQ_API_KEY")
    monkeypatch.setattr(A, "call", boom)
    a, b = A.compare_answers("q", NLU, rr_ok(), "gpt-oss-120b", "qwen3-27b")
    for out in (a, b):
        assert out["error"] == "API connection error" and out["source"] == "fallback"
        assert "Podiums: 9" in out["answer"]                       # the facts are still shown
    assert {a["model"], b["model"]} == {"gpt-oss-120b", "qwen3-27b"}


def test_success_records_latency_and_tokens(monkeypatch):
    monkeypatch.setattr(A, "call", lambda m, msgs, **k: C.LLMResponse("Pérez took 9 podiums.", m, "id", 12.3, 500, 20))
    out = A.grounded_answer("q", NLU, rr_ok(), "gpt-oss-20b")
    assert out["source"] == "llm" and out["tokens_in"] == 500 and out["tokens_out"] == 20 and out["error"] is None
    rec = A.turn_record("q", NLU, rr_ok(), [out])
    for k in ("message", "intent", "entities", "template", "cypher", "results", "answers"):
        assert k in rec
    assert {"prompt", "model", "latency_ms", "tokens_in", "tokens_out", "answer"} <= set(rec["answers"][0])


def test_unknown_model_and_missing_key(monkeypatch):
    with pytest.raises(C.LLMError):
        C.call("nope", "hi")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("f1_llm.config._DOTENV", {})
    with pytest.raises(C.LLMError, match="no API key"):
        C.call("gpt-oss-20b", "hi")


def test_llm_function_plugs_into_explain(monkeypatch):
    from f1_predict.explain import explain
    pred = type("P", (), {})()
    calls = []
    monkeypatch.setattr(A, "call", lambda m, msgs, **k: calls.append(m) or C.LLMResponse("text", m, "id", 5, 10, 2))
    fn = A.make_llm_fn("gpt-oss-120b")
    assert fn("prompt") == "text" and fn.last["tokens_in"] == 10
    monkeypatch.setattr("f1_predict.explain.build_prompt", lambda *a, **k: {"text": "p"})
    monkeypatch.setattr("f1_predict.explain.fallback_explanation", lambda *a, **k: "fallback")

    def boom(*a, **k):
        raise C.LLMError("down")
    monkeypatch.setattr(A, "call", boom)
    res = explain(pred, [], {}, A.make_llm_fn("gpt-oss-120b"))
    assert res["error"] == "API connection error" and res["text"] == "fallback"


# ------------------------------------------------------------------ client against a local OpenAI-style server
class _Stub(BaseHTTPRequestHandler):
    script: list = []
    seen: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Stub.seen.append(body)
        status, payload, headers = _Stub.script.pop(0)
        self.send_response(status)
        for k, v in headers.items():
            self.send_header(k, v)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode())

    def log_message(self, *a):
        pass


def _ok(text):
    return (200, {"id": "x", "object": "chat.completion", "created": 0, "model": "stub",
                  "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
                  "usage": {"prompt_tokens": 111, "completion_tokens": 7, "total_tokens": 118}}, {})


@pytest.fixture
def stub(monkeypatch):
    pytest.importorskip("openai")
    srv = HTTPServer(("127.0.0.1", 0), _Stub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("STUB_KEY", "k")
    MODELS["stub"] = ModelSpec("stub", "stub-model", f"http://127.0.0.1:{srv.server_port}/v1", "STUB_KEY", "test", "0",
                               extra={"reasoning_effort": "low"}, default=False)
    _Stub.seen.clear()
    yield _Stub
    srv.shutdown()
    MODELS.pop("stub", None)


def test_client_tokens_think_tags_retry_and_dropped_fields(stub):
    stub.script = [(429, {"error": {"message": "rate"}}, {"retry-after": "0"}),
                   (400, {"error": {"message": "unknown field reasoning_effort"}}, {}),
                   _ok("<think>hidden</think> Pérez took 9 podiums.")]
    r = C.call("stub", [{"role": "user", "content": "hi"}])
    assert r.text == "Pérez took 9 podiums." and r.tokens_in == 111 and r.tokens_out == 7 and r.retries == 2
    assert stub.seen[0]["temperature"] == 0 and stub.seen[0]["reasoning_effort"] == "low"
    assert "reasoning_effort" not in stub.seen[-1]             # dropped after the 400


def test_client_empty_answer_is_an_error(stub):
    stub.script = [_ok("")]
    with pytest.raises(C.LLMError, match="empty answer"):
        C.call("stub", "hi")


# ------------------------------------------------------------------ metrics
def test_correctness_accepts_words_rates_and_surnames():
    q = "How many podiums did Perez get in 2023?"
    assert M.correctness("In 2023 Perez took nine podiums.", q, list(ROWS[0]), ROWS)["correct"]
    assert not M.correctness("Pérez took 8 podiums.", q, list(ROWS[0]), ROWS)["correct"]
    rows = [{"Constructor": "Ferrari", "Reliability": 0.84}]
    assert M.correctness("Ferrari cars were classified 84% of the time.", "How reliable were Ferrari?", list(rows[0]), rows)["correct"]


def test_faithfulness_flags_invented_numbers_and_names():
    names = ["Max Verstappen", "Sergio Pérez"]
    ok = M.unsupported("Sergio Pérez scored 260 points in 22 races in 2023.", ROWS, "points in 2023", "", names)
    assert ok["faithful"]
    bad = M.unsupported("Pérez had 9 podiums (41%), behind Max Verstappen.", ROWS, "podiums 2023", "", names)
    assert bad["extra_numbers"] == [41.0] and bad["extra_names"] == ["Max Verstappen"]


def test_refusal_detector():
    assert M.refused("The knowledge graph doesn't include lap times, so I can't tell you that.")
    assert M.refused("That information is not available in the data.")
    assert not M.refused("Hamilton won 11 races in 2020.")


# ------------------------------------------------------------------ the evaluation script end to end (stand-in model)
def test_evaluate_llm_offline(tmp_path):
    ctx = os.path.join(ROOT, "tests", "fixtures", "llm_contexts.json")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "evaluate_llm.py"), "--contexts", ctx, "--fake",
                        "--versions", "v1", "v2", "--out", str(tmp_path)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    for f in ("answers.csv", "metrics.csv", "metrics.md", "llm_failures.md", "qualitative_sheet.csv", "llm_answers.csv"):
        assert (tmp_path / f).exists(), f
    md = (tmp_path / "metrics.md").read_text()
    assert "Zero-shot vs few-shot" in md and "Before and after" in md
