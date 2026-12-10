"""One call to a chat model, with latency and token counts (Section 3: every turn is logged with both).

    from f1_llm.client import call, LLMError
    r = call("gpt-oss-120b", [{"role": "system", "content": ...}, {"role": "user", "content": ...}])
    r.text, r.latency_ms, r.tokens_in, r.tokens_out, r.model_id

Failures (no key, network, 4xx/5xx, empty answer) raise LLMError.  The caller turns that into the only
message the interface may show: "API connection error" (see answer.py).

Free tiers limit tokens per minute (Groq: 8K TPM per model), so the client keeps a 60-second window of
its own usage per model and waits before a call would cross the limit; a 429 is retried after the
`retry-after` the server sends.  temperature = 0 so the model comparison is reproducible.
"""
from __future__ import annotations

import re
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass

from .config import MODELS, ModelSpec, api_key

API_ERROR = "API connection error"
THINK = re.compile(r"<think>.*?</think>", re.S | re.I)


class LLMError(RuntimeError):
    """Any failure to get an answer.  `str(e)` is the technical detail (for the log, not the UI)."""


@dataclass
class LLMResponse:
    text: str
    model_key: str
    model_id: str
    latency_ms: float
    tokens_in: int | None
    tokens_out: int | None
    retries: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------ pacing under the tokens-per-minute limit
class _Window:
    def __init__(self, tpm: int):
        self.tpm, self.used, self.lock = tpm, deque(), threading.Lock()

    def wait(self, need: int):
        while True:
            with self.lock:
                now = time.time()
                while self.used and now - self.used[0][0] > 60:
                    self.used.popleft()
                total = sum(t for _, t in self.used)
                if total + need <= self.tpm * 0.9 or not self.used:
                    return
                sleep = 60 - (now - self.used[0][0]) + 0.5
            time.sleep(max(0.5, sleep))

    def add(self, tokens: int):
        with self.lock:
            self.used.append((time.time(), tokens))


_WINDOWS: dict[str, _Window] = {}
_CLIENTS: dict[str, object] = {}


def _client(spec: ModelSpec, key: str):
    from openai import OpenAI
    ck = f"{spec.base_url}|{key[-6:]}"
    if ck not in _CLIENTS:
        # gzip only: some Windows installs have an httpx/brotli version mismatch that breaks "br" replies
        _CLIENTS[ck] = OpenAI(base_url=spec.base_url, api_key=key, timeout=60, max_retries=0,
                              default_headers={"Accept-Encoding": "gzip, deflate"})
    return _CLIENTS[ck]


def estimate_tokens(messages) -> int:
    return sum(len(m["content"]) for m in messages) // 4 + 50


def call(model_key: str, messages, max_tokens: int = 700, temperature: float = 0.0,
         max_retries: int = 4) -> LLMResponse:
    if model_key not in MODELS:
        raise LLMError(f"unknown model '{model_key}'")
    spec = MODELS[model_key]
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    key = api_key(spec)
    if not key:
        raise LLMError(f"no API key: set {spec.key_env}")
    try:
        client = _client(spec, key)
    except ImportError as e:
        raise LLMError("the 'openai' package is not installed (pip install openai)") from e
    win = _WINDOWS.setdefault(model_key, _Window(spec.tpm))

    extra = dict(spec.extra)
    retries, last = 0, None
    while retries <= max_retries:
        need = estimate_tokens(messages) + max_tokens // 2
        win.wait(need)
        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(model=spec.model_id, messages=messages, temperature=temperature,
                                                  max_tokens=max_tokens, extra_body=extra or None)
        except Exception as e:                                    # openai.APIError & co, network errors
            last = e
            status = getattr(e, "status_code", None)
            win.add(need)
            if status == 400 and extra:                           # a provider rejected an optional field: drop them
                extra, retries = {}, retries + 1
                continue
            if status in (429, 500, 502, 503, 504) or status is None:
                retry_after = _retry_after(e) or min(60, 2 ** (retries + 1))
                if retry_after > 120:                             # daily quota used up: fail now, don't hang
                    raise LLMError(f"rate limit, retry in {retry_after:.0f}s (daily quota?): {e}") from e
                retries += 1
                if retries <= max_retries:
                    time.sleep(retry_after)
                    continue
            raise LLMError(f"{type(e).__name__}: {e}") from e
        latency = (time.perf_counter() - t0) * 1000
        usage = getattr(resp, "usage", None)
        t_in = getattr(usage, "prompt_tokens", None) if usage else None
        t_out = getattr(usage, "completion_tokens", None) if usage else None
        win.add((t_in or 0) + (t_out or 0) or need)
        text = (resp.choices[0].message.content or "") if resp.choices else ""
        text = THINK.sub("", text).strip()
        if not text:
            raise LLMError(f"empty answer from {spec.model_id} (finish_reason="
                           f"{resp.choices[0].finish_reason if resp.choices else '?'})")
        return LLMResponse(text, model_key, spec.model_id, round(latency, 1), t_in, t_out, retries)
    raise LLMError(f"gave up after {max_retries} retries: {last}")


def _retry_after(e) -> float | None:
    try:
        v = e.response.headers.get("retry-after")
        return float(v) + 0.5 if v else None
    except Exception:
        return None