"""Graph retrieval layer (Section 2): NLU result -> template -> Cypher -> rows (+ subgraph).

    from f1_graph.retriever import Retriever
    from f1_graph.executor import Neo4jExecutor
    retriever = Retriever(Neo4jExecutor())
    rr = retriever.retrieve(nlu_result)          # nlu_result from f1_nlu.pipeline (status 'ready')
    rr.status   -> 'ok' | 'empty' | 'skipped' | 'no_template' | 'error'
    rr.rows, rr.columns, rr.cypher, rr.params, rr.scope, rr.graph, rr.message
    rr.direct_reading()   -> plain wording of the rows (the fallback when the LLM call fails)

The language model never writes Cypher and never fills a gap: an empty result is reported as
"the knowledge graph has no data for that question" by this layer.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

from .executor import clean_params, present_graph
from .router import requirement_met, select
from .templates import PARAM_KEYS, T

NO_DATA = "The knowledge graph has no data for that question."
NOT_RETRIEVAL = {"podium_prediction", "out_of_scope"}


@dataclass
class RetrievalResult:
    status: str
    intent: str | None = None
    template_id: str | None = None
    template_reason: str = ""
    template_description: str = ""
    cypher: str = ""
    params: dict = field(default_factory=dict)
    columns: list = field(default_factory=list)
    rows: list = field(default_factory=list)
    scope: str = ""
    message: str = ""
    graphical: bool = False
    graph: dict | None = None            # {"nodes", "edges", "statements", "patterns"} for graphical results
    subgraph_cypher: str = ""
    latency_ms: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def direct_reading(self, max_rows: int = 10) -> str:
        """The facts as plain sentences, no LLM: used when the API call fails or no key is set."""
        if self.status != "ok":
            return self.message or NO_DATA
        lines = []
        for r in self.rows[:max_rows]:
            lines.append("; ".join(f"{k.replace('_', ' ')}: {_fmt(v)}" for k, v in r.items() if v is not None))
        more = f" (+{len(self.rows) - max_rows} more rows)" if len(self.rows) > max_rows else ""
        return "From the knowledge graph:\n- " + "\n- ".join(lines) + more

    def context_text(self, max_rows: int = 25) -> str:
        """Compact table for the LLM prompt (Member 3)."""
        if self.status != "ok":
            return self.message or NO_DATA
        head = " | ".join(self.columns)
        body = "\n".join(" | ".join(_fmt(r.get(c)) for c in self.columns) for r in self.rows[:max_rows])
        return f"{head}\n{body}"


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, list):
        return ", ".join(_fmt(x) for x in v)
    return "" if v is None else str(v)


# ------------------------------------------------------------------ parameters from the NLU entities
def params_from_nlu(nlu) -> dict:
    """Flat Cypher parameters from Member 1's NLUResult (or its to_dict()).

    Uses every extracted entity, not only the slots listed in INTENTS[...].uses, so a race named in a
    driver question ("Hamilton at the 2021 British GP") still reaches the template.
    """
    d = nlu if isinstance(nlu, dict) else nlu.to_dict()
    p = {k: None for k in PARAM_KEYS}
    p.update({k: v for k, v in (d.get("params") or {}).items() if v is not None})
    ents = d.get("entities") or {}
    drivers = ents.get("driver") or []
    if drivers:
        p["driver_id"], p["driver_name"] = drivers[0]["id"], drivers[0]["name"]
    if len(drivers) > 1:
        p["driver2_id"], p["driver2_name"] = drivers[1]["id"], drivers[1]["name"]
    if ents.get("constructor"):
        p["constructor_id"], p["constructor_name"] = ents["constructor"][0]["id"], ents["constructor"][0]["name"]
    if ents.get("circuit"):
        p["circuit_id"], p["circuit_name"] = ents["circuit"][0]["id"], ents["circuit"][0]["name"]
    if ents.get("race"):
        r = ents["race"][0]
        p.update(grand_prix=r.get("grand_prix"), race_year=r.get("year"), race_id=r.get("race_id"),
                 race_exists=r.get("exists"))
        if r.get("race_id") and r.get("circuit_id") and p.get("circuit_id") is None:
            p["circuit_id"] = r["circuit_id"]
        if r.get("race_id"):
            p["grand_prix"] = None            # the race id already pins it down
    if ents.get("season"):
        s = ents["season"][0]
        p["year_from"], p["year_to"] = s.get("year_from"), s.get("year_to")
        p["season_kind"] = s.get("kind")
    if p.get("year_from") is not None and p.get("year_from") == p.get("year_to"):
        p["year"] = p["year_from"]
    return p


class Retriever:
    def __init__(self, executor, with_subgraph: bool = True):
        self.ex = executor
        self.with_subgraph = with_subgraph

    def retrieve(self, nlu, question: str | None = None) -> RetrievalResult:
        d = nlu if isinstance(nlu, dict) else nlu.to_dict()
        intent, status = d.get("intent"), d.get("status")
        question = question or d.get("message_text") or ""
        if status != "ready" or intent in NOT_RETRIEVAL:
            return RetrievalResult("skipped", intent=intent, message="no retrieval for this turn")
        params = params_from_nlu(d)
        return self.run_intent(intent, params, question)

    def run_intent(self, intent: str, params: dict, question: str = "") -> RetrievalResult:
        tid, reason, extra = select(intent, params, question)
        if tid is None:
            return RetrievalResult("no_template", intent=intent, template_reason=reason,
                                   message=f"I can't look that up in the knowledge graph ({reason}).")
        return self.run_template(tid, params, reason=reason, extra=extra, intent=intent)

    def run_template(self, tid: str, params: dict, reason: str = "", extra: dict | None = None,
                     intent: str | None = None) -> RetrievalResult:
        t = T[tid]
        p = {k: None for k in PARAM_KEYS}
        p.update(params)
        for k, v in t.defaults.items():
            if p.get(k) is None:
                p[k] = v
        p.update(extra or {})
        rr = RetrievalResult("ok", intent=intent or t.intent, template_id=tid, template_reason=reason,
                             template_description=t.description, cypher=t.cypher.strip(), scope=t.scope,
                             graphical=t.graphical)
        rr.params = clean_params({k: v for k, v in p.items() if v is not None or k in PARAM_KEYS})

        ok, missing = requirement_met(tid, p)
        race_missing = p.get("race_exists") is False
        if not ok and not race_missing:
            rr.status, rr.message = "no_template", f"I need more information for this question (missing: {', '.join(missing)})."
            return rr

        t0 = time.perf_counter()
        try:
            cols, rows = self.ex.run(rr.cypher, rr.params)
        except Exception as e:                                   # graph down, syntax error, ...
            rr.status, rr.error = "error", f"{type(e).__name__}: {e}"
            rr.message = "The knowledge graph could not be queried right now."
            rr.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            return rr
        rr.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        rr.columns, rr.rows = cols, rows

        if self._is_empty(t, rows):
            rr.status, rr.rows = "empty", []
            rr.message = self._empty_message(t, p)
            return rr
        if t.graphical and self.with_subgraph and t.subgraph:
            rr.subgraph_cypher = t.subgraph.strip()
            try:
                rr.graph = present_graph(self.ex.graph(rr.subgraph_cypher, rr.params))
            except Exception as e:
                rr.graph = {"nodes": [], "edges": [], "statements": [], "patterns": [], "error": str(e)}
        return rr

    @staticmethod
    def _is_empty(t, rows) -> bool:
        if not rows:
            return True
        if t.empty_col and len(rows) == 1 and rows[0].get(t.empty_col) in (0, None):
            return True
        return False

    @staticmethod
    def _empty_message(t, p) -> str:
        notes = []
        if p.get("race_exists") is False and p.get("grand_prix"):
            yr = f"{p['race_year']} " if p.get("race_year") else ""
            notes.append(f"There is no {yr}{p['grand_prix']} in the knowledge graph.")
        yt = p.get("year_to") or p.get("race_year")
        if t.intent == "pit_stops_strategy" and yt and yt < 2011:
            notes.append("Pit-stop data only exists from 2011.")
        if tid_uses_qualifying(t.id) and yt and yt < 1994:
            notes.append("Qualifying records only exist from 1994.")
        if (p.get("year_from") or 0) > 2024:
            notes.append("The graph covers the 1950-2024 seasons.")
        return " ".join([NO_DATA] + notes)


def tid_uses_qualifying(tid: str) -> bool:
    return tid in ("h2h_qualifying", "qualifying_ranking", "driver_qualifying")
