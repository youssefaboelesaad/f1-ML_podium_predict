"""Which language models the assistant can use (Section 3: compare >= 3 models, mixed families and sizes).

Every provider below speaks the OpenAI chat-completions protocol, so one client (client.py) covers
them all; only the base URL, the model id and the API-key variable change.

Default line-up (all free on one Groq key, checked December 2026):
    gpt-oss-120b   OpenAI open-weight, 120B (mixture of experts)   - large
    gpt-oss-20b    OpenAI open-weight, 20B                         - small, same family as the large one
    qwen3-27b      Alibaba Qwen, 27B                               - a different family
Groq retired llama-3.1-8b-instant / llama-3.3-70b-versatile from the free tier in August 2026, which is
why they are not the defaults.  Optional extras (Gemini, OpenRouter, a local Ollama model) are listed
too; a model only shows up as "available" when its key is set.

API keys are NEVER in the repository.  They are read from environment variables, or from a local
`.env` file (KEY=value lines) that is listed in .gitignore.

To change the line-up without touching code, put a JSON file at llm_models.json (or point
F1_LLM_MODELS at one) with entries shaped like MODELS below; it is merged over the defaults.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

GROQ = "https://api.groq.com/openai/v1"
OPENROUTER = "https://openrouter.ai/api/v1"
GEMINI = "https://generativelanguage.googleapis.com/v1beta/openai/"
OLLAMA = "http://localhost:11434/v1"


@dataclass(frozen=True)
class ModelSpec:
    key: str                  # short name used in the UI, the logs and the reports
    model_id: str             # the provider's model id
    base_url: str
    key_env: str | None       # environment variable that holds the API key (None = no key, e.g. Ollama)
    family: str
    size: str
    tpm: int = 8000           # tokens per minute allowed (free tier); the client paces itself under it
    extra: dict = field(default_factory=dict)   # provider-specific request fields (e.g. reasoning effort)
    default: bool = True      # part of the standard comparison


MODELS: dict[str, ModelSpec] = {m.key: m for m in [
    ModelSpec("gpt-oss-120b", "openai/gpt-oss-120b", GROQ, "GROQ_API_KEY", "OpenAI gpt-oss", "120B (MoE, ~5B active)",
              extra={"reasoning_effort": "low", "include_reasoning": False}),
    ModelSpec("gpt-oss-20b", "openai/gpt-oss-20b", GROQ, "GROQ_API_KEY", "OpenAI gpt-oss", "20B (MoE, ~3.6B active)",
              extra={"reasoning_effort": "low", "include_reasoning": False}),
    ModelSpec("qwen3-27b", "qwen/qwen3.8-27b", GROQ, "GROQ_API_KEY", "Alibaba Qwen", "27B",
              extra={"reasoning_format": "hidden"}),
    # ---- optional extras (not in the default comparison; set the key and pass --models to use them)
    ModelSpec("gemini-flash", "gemini-2.5-flash", GEMINI, "GEMINI_API_KEY", "Google Gemini", "undisclosed",
              tpm=250000, default=False),
    ModelSpec("openrouter-free", "meta-llama/llama-3.3-70b-instruct:free", OPENROUTER, "OPENROUTER_API_KEY",
              "Meta Llama", "70B", tpm=100000, default=False),
    ModelSpec("ollama-llama3.2", "llama3.2:3b", OLLAMA, None, "Meta Llama (local)", "3B", tpm=10**9, default=False),
]}


def _load_overrides():
    path = os.environ.get("F1_LLM_MODELS", os.path.join(ROOT, "llm_models.json"))
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        for key, spec in json.load(fh).items():
            base = MODELS.get(key)
            fields = {**(base.__dict__ if base else {}), **spec, "key": key}
            MODELS[key] = ModelSpec(**fields)


_load_overrides()


# ------------------------------------------------------------------ keys
_DOTENV: dict | None = None


def _dotenv() -> dict:
    global _DOTENV
    if _DOTENV is None:
        _DOTENV = {}
        for path in (os.path.join(ROOT, ".env"), os.path.join(os.getcwd(), ".env")):
            if os.path.exists(path):
                raw = open(path, "rb").read()
                # PowerShell's `echo ... > .env` writes UTF-16; Notepad may add a BOM
                enc = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
                if True:
                    for line in raw.decode(enc, errors="ignore").splitlines():
                        line = line.strip()
                        if line and not line.startswith("#") and "=" in line:
                            k, v = line.split("=", 1)
                            _DOTENV.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    return _DOTENV


def api_key(spec: ModelSpec) -> str | None:
    if spec.key_env is None:
        return "ollama"                       # local server, any non-empty string works
    return os.environ.get(spec.key_env) or _dotenv().get(spec.key_env) or None


def available_models(include_optional: bool = False) -> list[str]:
    """Models whose key is set: what the chat's two model pickers should offer."""
    return [k for k, m in MODELS.items() if (m.default or include_optional) and api_key(m)]


def default_models() -> list[str]:
    return [k for k, m in MODELS.items() if m.default]
