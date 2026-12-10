"""Session state owned by the NLU stage: the entity cache, the cached intent and any open
clarification.  The Streamlit app (Member 4) keeps one Session per user and calls
`snapshot()` to show the cache in the sidebar so a follow-up is traceable."""
from __future__ import annotations

from dataclasses import dataclass, field

SLOTS = ("driver", "constructor", "circuit", "race", "season")


def empty_entities() -> dict:
    return {s: [] for s in SLOTS}


def label_of(ent: dict) -> str:
    t = ent["type"]
    if t in ("driver", "constructor", "circuit"):
        return ent["name"]
    if t == "race":
        return f'{ent["grand_prix"]} {ent["year"]}' if ent.get("year") else ent["grand_prix"]
    if t == "season":
        a, b = ent.get("year_from"), ent.get("year_to")
        if a and b and a == b:
            return str(a)
        if a and b:
            return f"{a}-{b}"
        return f"{a}+" if a else f"up to {b}"
    return str(ent)


@dataclass
class Session:
    intent: str | None = None
    entities: dict = field(default_factory=empty_entities)
    pending: dict | None = None          # open clarification question, if any
    turns: int = 0

    def snapshot(self) -> dict:
        """Human-readable view of the cache for the interface."""
        out = {"intent": self.intent}
        for slot in SLOTS:
            out[slot] = [label_of(e) for e in self.entities[slot]]
        out["waiting_for_clarification"] = self.pending["question"] if self.pending else None
        return out

    def clear(self):
        self.intent, self.entities, self.pending, self.turns = None, empty_entities(), None, 0
