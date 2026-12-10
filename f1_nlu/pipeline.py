"""NLU pipeline: message -> intent + entities (+ clarification / refusal / follow-up handling).

    process(message, session) -> NLUResult

Statuses
  ready          intent and every required entity known; `params` can go straight into a Cypher template
  prediction     podium_prediction intent: open the prediction view, pre-filled from `prefill`
  clarify        a required entity is missing or a name is ambiguous: show `message` as a question
  rephrase       the classifier is not sure: ask the user to rephrase (never guess)
  out_of_scope   the knowledge graph cannot answer this: refuse, no retrieval, cache untouched
"""
from __future__ import annotations

import copy
import re
from dataclasses import asdict, dataclass, field

from .cache import SLOTS, Session, empty_entities, label_of
from .embedding_classifier import EmbeddingIntentClassifier, load_embedder
from .extractor import EntityExtractor, Extraction
from .gazetteer import Gazetteer
from .intents import (INTENTS, OUT_OF_SCOPE, PODIUM_PREDICTION, UNCERTAIN, training_examples)
from .rule_classifier import MIN_SCORE, Prediction, RuleBasedClassifier
from .text import tokenize

FOLLOWUP_RX = re.compile(r"^\s*(and|also|what about|how about|what of|same (for|question|but)|then|ok(ay)?,?\s+and|now|try)\b", re.I)
YEAR_NEEDED_RX = re.compile(r"\b(who won|winner|podium|top (three|3)|finishers|what date|when was|date of)\b", re.I)  # plural "winners" = all years

OOS_MESSAGE = ("Sorry, I don't have the knowledge to answer that. I can answer questions about Formula 1 results, "
               "drivers, teams, circuits, qualifying and grids, pit stops and seasons from my knowledge graph, "
               "and I can predict a driver's podium chances.")
REPHRASE_MESSAGE = ("I'm not sure what you want to know. Could you rephrase the question? For example: "
                    "\"How many wins did Hamilton have at Silverstone before 2020?\" or "
                    "\"Who won the 2019 German Grand Prix?\"")
MASK_WORDS = {"driver": "driver", "constructor": "team", "circuit": "circuit", "race": "grand prix", "season": "year"}


def mask_text(text: str, spans: list[dict]) -> str:
    """Replace entity mentions by their type word so names do not steer the embedding."""
    out, pos = [], 0
    for sp in sorted(spans, key=lambda s: (s["start"], -s["end"])):
        if sp["start"] < pos:
            continue
        out.append(text[pos:sp["start"]])
        out.append(MASK_WORDS[sp["type"]])
        pos = sp["end"]
    out.append(text[pos:])
    masked = "".join(out)
    return re.sub(r"\b(grand prix)(\s+(grand prix|year))+", r"\1", masked)


@dataclass
class NLUResult:
    status: str
    message_text: str
    intent: str | None = None
    intent_source: str = ""           # 'classifier' | 'cache' | 'clarification'
    classifier: str = ""
    confidence: dict = field(default_factory=dict)
    entities: dict = field(default_factory=empty_entities)
    params: dict = field(default_factory=dict)      # flat parameters for the Cypher template
    message: str = ""                 # question / refusal to show the user
    clarification: dict | None = None
    prefill: dict = field(default_factory=dict)     # podium_prediction only
    cache_before: dict = field(default_factory=dict)
    cache_after: dict = field(default_factory=dict)
    trace: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class NLUPipeline:
    def __init__(self, gazetteer: Gazetteer, mode: str = "embedding", embedder=None,
                 min_score: float = 0.45, margin: float = 0.03, dominance_ratio: float = 10.0,
                 build_embedding: bool = False):
        assert mode in ("rule", "embedding")
        self.mode = mode
        self.g = gazetteer
        self.extractor = EntityExtractor(gazetteer, dominance_ratio=dominance_ratio)
        self.rule = RuleBasedClassifier()
        self.emb: EmbeddingIntentClassifier | None = None
        if mode == "embedding" or build_embedding:
            texts, labels = training_examples()
            masked = [mask_text(t, self.extractor.extract(t).spans) for t in texts]
            self.emb = EmbeddingIntentClassifier(embedder or load_embedder(), min_score, margin).fit(masked, labels)

    # ================================================================== classification only (evaluation)
    def classify_text(self, text: str) -> dict:
        """Both classifiers on one message, with no session: used by the evaluation scripts."""
        ex = self.extractor.extract(text)
        counts = {s: len(v) for s, v in ex.entities.items()}
        for c in ex.clarifications:
            counts[c["slot"]] = counts.get(c["slot"], 0) + 1
        masked = mask_text(text, ex.spans)
        return {"rule": self.rule.classify(text, counts),
                "embedding": self.emb.classify(masked) if self.emb else None,
                "masked": masked, "counts": counts}

    # ================================================================== main entry
    def process(self, message: str, session: Session) -> NLUResult:
        text = (message or "").strip()
        before = session.snapshot()
        session.turns += 1
        if not text:
            return self._finish(session, NLUResult("rephrase", text, message=REPHRASE_MESSAGE), before, False)

        if session.pending:
            resolved = self._answer_pending(text, session, before)
            if resolved is not None:
                return resolved
            session.pending = None                      # the user moved on to a new question

        ex = self.extractor.extract(text)
        eff, pronoun_notes = self._apply_pronouns(ex, session)
        counts = {s: len(v) for s, v in eff.items()}
        for c in ex.clarifications:                     # an ambiguous name is still a mention of that slot
            counts[c["slot"]] = counts.get(c["slot"], 0) + 1
        masked = mask_text(text, ex.spans)

        rule_pred = self.rule.classify(text, counts)
        pred = self.emb.classify(masked) if self.mode == "embedding" else rule_pred
        trace = {"mode": self.mode, "masked_text": masked if self.mode == "embedding" else None,
                 "spans": ex.spans, "pronouns": sorted(ex.pronouns), "pronoun_fill": pronoun_notes,
                 "scores": {k: round(v, 3) for k, v in pred.scores.items()},
                 "evidence": [list(e) for e in pred.evidence[:8]], "prediction_hints": ex.prediction_hints}

        # ---------------- follow-up: no new intent named -> keep the cached intent
        named = rule_pred.label != UNCERTAIN
        has_slots = any(ex.entities[s] for s in SLOTS) or bool(ex.clarifications)
        short = len(tokenize(text)) <= 5
        followup = bool(session.intent) and not named and (
            bool(FOLLOWUP_RX.match(text)) or (pred.label == UNCERTAIN and (has_slots or ex.pronouns))
            or (short and has_slots))
        if followup:
            intent, source = session.intent, "cache"
        else:
            intent, source = pred.label, "classifier"

        # "How many wins did he have?" in a new chat: the pronoun points to nothing, so keep the intent the
        # question words name (if one clearly leads) and let the missing-entity check ask "which driver?"
        if intent == UNCERTAIN and ex.pronouns and not (eff["driver"] or eff["constructor"]) and rule_pred.scores:
            ranked = sorted(rule_pred.scores.items(), key=lambda kv: kv[1], reverse=True)
            top, best = ranked[0]
            runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
            if best > 0 and best > runner_up and top in INTENTS and top not in (OUT_OF_SCOPE, PODIUM_PREDICTION):
                intent, source = top, "classifier"
                trace["pronoun_without_referent"] = top

        # just a name ("hamilton") in a new chat: ask what they want to know about it
        if intent == UNCERTAIN and has_slots and not session.intent and not ex.clarifications and short:
            named_ents = [label_of(e) for s in SLOTS for e in ex.entities[s]]
            return self._finish(session, NLUResult("rephrase", text, classifier=pred.method,
                                                   message=f"What would you like to know about {', '.join(named_ents)}?",
                                                   confidence=self._conf(pred), trace=trace), before, False)

        if intent == UNCERTAIN:
            return self._finish(session, NLUResult("rephrase", text, classifier=pred.method, message=REPHRASE_MESSAGE,
                                                   confidence=self._conf(pred), trace=trace), before, False)
        if intent == OUT_OF_SCOPE:
            # out-of-scope never clears the cache (see Session) and never triggers retrieval
            return self._finish(session, NLUResult("out_of_scope", text, intent=OUT_OF_SCOPE, classifier=pred.method,
                                                   message=OOS_MESSAGE, confidence=self._conf(pred), trace=trace),
                                before, False)

        spec = INTENTS[intent]
        trace["followup"] = followup
        entities = self._merge(session, eff, ex, spec) if followup else eff
        result = NLUResult("ready", text, intent=intent, intent_source=source, classifier=pred.method,
                           confidence=self._conf(pred), entities=entities, trace=trace)

        if ex.clarifications:                           # ambiguous name beats everything else
            return self._ask(session, result, ex.clarifications[0], entities, before, queue=ex.clarifications[1:])

        if intent == PODIUM_PREDICTION:
            result.status = "prediction"
            result.prefill = self._prefill(entities, ex.prediction_hints)
            result.params = self._params(entities, spec)
            return self._finish(session, result, before, True)

        missing = self._missing(spec, entities, text)
        if missing:
            return self._ask(session, result, missing, entities, before)
        result.params = self._params(entities, spec)
        return self._finish(session, result, before, True)

    # ================================================================== helpers
    @staticmethod
    def _conf(pred: Prediction) -> dict:
        return {"label": pred.label, "score": round(pred.score, 3), "margin": round(pred.margin, 3)}

    @staticmethod
    def _apply_pronouns(ex: Extraction, session: Session):
        """'How many points did he score in 2019?' -> reuse the cached driver (only if none was named)."""
        eff = copy.deepcopy(ex.entities)
        notes = []
        cached = session.entities
        for pron, slot in (("driver", "driver"), ("constructor", "constructor"), ("circuit", "circuit")):
            if pron in ex.pronouns and not eff[slot] and cached[slot]:
                eff[slot] = copy.deepcopy(cached[slot][:1])
                notes.append(f"'{pron}' pronoun -> cached {slot}: {label_of(cached[slot][0])}")
        if "driver_or_constructor" in ex.pronouns and not eff["driver"] and not eff["constructor"]:
            slot = "constructor" if cached["constructor"] else "driver"
            if cached[slot]:
                eff[slot] = copy.deepcopy(cached[slot][:1])
                notes.append(f"'they/their' -> cached {slot}: {label_of(cached[slot][0])}")
        return eff, notes

    def _merge(self, session: Session, eff: dict, ex: Extraction, spec) -> dict:
        """Follow-up: start from the cache, replace only the slots the new message names."""
        out = copy.deepcopy(session.entities)
        for slot in SLOTS:
            new = eff[slot]
            if not new:
                continue
            if slot == "driver" and spec.label == "head_to_head" and len(out["driver"]) == 2 and len(new) == 1:
                out["driver"] = [out["driver"][0], new[0]]              # 'What about Norris?' swaps the 2nd driver
            elif slot == "season" and out["race"] and not eff["race"] and new[0]["kind"] == "single":
                out["race"] = [self.extractor.rebind_race(r, new[0]["year_from"]) for r in out["race"]]
                out["season"] = new
            else:
                out[slot] = new
        return out

    def _missing(self, spec, ents: dict, text: str) -> dict | None:
        for slot, n in spec.required.items():
            have = len(ents[slot])
            if have < n:
                if slot == "driver" and n == 2 and have == 1:
                    q = f"Which driver should I compare {ents['driver'][0]['name']} with?"
                elif slot == "driver" and n == 2:
                    q = "Which two drivers should I compare?"
                elif slot == "driver":
                    q = "Which driver do you mean?"
                else:
                    q = "Which season (or range of years) do you mean?"
                return {"slot": slot, "reason": "missing", "question": q, "candidates": []}
        for group in spec.any_of:
            if not any(ents[s] for s in group):
                q = {("constructor", "season"): "Which team or which season do you mean?",
                     ("race", "circuit"): "Which Grand Prix (and year) or which circuit do you mean?"}.get(
                    tuple(group), "Which " + " or ".join(group) + " do you mean?")
                return {"slot": group[0], "reason": "missing", "question": q, "candidates": []}
        if spec.label == "race_circuit_facts" and YEAR_NEEDED_RX.search(text):
            for r in ents["race"]:
                if r.get("year") is None and not ents["season"]:
                    return {"slot": "season", "reason": "missing",
                            "question": f"Which year's {r['grand_prix']} do you mean?", "candidates": []}
        return None

    def _ask(self, session, result: NLUResult, clar: dict, entities: dict, before, queue=None,
             original_text: str | None = None) -> NLUResult:
        result.status = "clarify"
        result.message = clar["question"]
        result.clarification = clar
        session.pending = {"intent": result.intent, "entities": copy.deepcopy(entities), "slot": clar["slot"],
                           "reason": clar["reason"], "candidates": clar.get("candidates", []),
                           "question": clar["question"], "intent_source": result.intent_source,
                           "original_text": original_text or result.message_text,
                           "prediction_hints": result.trace.get("prediction_hints", {}),
                           "queue": list(queue or [])}   # further clarifications of the same message
        return self._finish(session, result, before, False)

    def _finish(self, session: Session, result: NLUResult, before: dict, commit: bool) -> NLUResult:
        if commit:
            session.intent = result.intent
            session.entities = copy.deepcopy(result.entities)
        result.cache_before = before
        result.cache_after = session.snapshot()
        return result

    # ================================================================== clarification replies
    def _answer_pending(self, text: str, session: Session, before: dict) -> NLUResult | None:
        p = session.pending
        spec = INTENTS[p["intent"]]
        ents = copy.deepcopy(p["entities"])
        low = text.lower()
        chosen = None

        if p["reason"] in ("ambiguous", "ambiguous_type") and p["candidates"]:
            words = set(re.findall(r"[a-z]+", re.sub(r"[^\w\s]", " ", self._plain(low))))
            ordinals = {"first": 0, "1": 0, "second": 1, "2": 1, "third": 2, "3": 2, "fourth": 3, "4": 3}
            idx = next((ordinals[w] for w in re.findall(r"[a-z0-9]+", low) if w in ordinals), None)
            hits = []
            for c in p["candidates"]:
                name_words = set(re.findall(r"[a-z]+", self._plain(c["name"].lower())))
                if words & name_words - {"f1", "team"} or (c.get("type") and c["type"] in low) or \
                        (c.get("type") == "constructor" and "team" in low):
                    hits.append(c)
            if len(hits) == 1:
                chosen = hits[0]
            elif idx is not None and idx < len(p["candidates"]):
                chosen = p["candidates"][idx]
            if chosen is None:
                return None
            etype = chosen.get("type") or p["slot"]
            ent = self.extractor.entity_from_id(etype, chosen["id"], text, "clarification")
            if ent is None:
                return None
            if etype == "driver" and spec.label == "head_to_head" and ents["driver"] and \
                    any(d["id"] == ent["id"] for d in ents["driver"]):
                return None
            ents[etype].append(ent)
            swap = {("driver_performance", "constructor"): "constructor_performance",
                    ("constructor_performance", "driver"): "driver_performance"}
            if (p["intent"], etype) in swap:            # 'Brabham' turned out to be the team, not the driver
                p = dict(p, intent=swap[(p["intent"], etype)])
                spec = INTENTS[p["intent"]]
        else:                                           # a missing slot: run the extractor on the reply
            ex = self.extractor.extract(text)
            slot = p["slot"]
            if not ex.entities[slot] and not any(ex.entities[s] for s in SLOTS):
                return None
            for s in SLOTS:
                if ex.entities[s]:
                    ents[s] = ents[s] + ex.entities[s] if (s == "driver" and spec.label == "head_to_head") else ex.entities[s]
            if ex.clarifications:
                return None                              # treat as a fresh question

        session.pending = None
        result = NLUResult("ready", text, intent=p["intent"], intent_source="clarification",
                           classifier="clarification", entities=ents,
                           trace={"resolved_clarification": p["question"], "followup": False,
                                  "prediction_hints": p.get("prediction_hints", {})})
        if p.get("queue"):                              # e.g. "Senna vs Prost": Senna answered, Prost still open
            nxt, rest = p["queue"][0], p["queue"][1:]
            result.intent_source = p.get("intent_source", result.intent_source)
            return self._ask(session, result, nxt, ents, before, queue=rest, original_text=p.get("original_text"))
        if p["intent"] == PODIUM_PREDICTION:
            result.status = "prediction"
            result.prefill = self._prefill(ents, p.get("prediction_hints", {}))
            result.params = self._params(ents, spec)
            return self._finish(session, result, before, True)
        missing = self._missing(spec, ents, p.get("original_text", ""))
        if missing:
            return self._ask(session, result, missing, ents, before, original_text=p.get("original_text"))
        result.params = self._params(ents, spec)
        return self._finish(session, result, before, True)

    @staticmethod
    def _plain(s: str) -> str:
        from .text import strip_accents
        return strip_accents(s)

    # ================================================================== outputs
    @staticmethod
    def _params(ents: dict, spec) -> dict:
        """Flat parameters for the Cypher templates (only the slots this intent uses)."""
        use = set(spec.uses)
        p: dict = {}
        if "driver" in use:
            for k, d in enumerate(ents["driver"][:2]):
                sfx = "" if k == 0 else "2"
                p[f"driver{sfx}_id"], p[f"driver{sfx}_name"] = d["id"], d["name"]
        if "constructor" in use and ents["constructor"]:
            p["constructor_id"], p["constructor_name"] = ents["constructor"][0]["id"], ents["constructor"][0]["name"]
        if "circuit" in use and ents["circuit"]:
            p["circuit_id"], p["circuit_name"] = ents["circuit"][0]["id"], ents["circuit"][0]["name"]
        if "race" in use and ents["race"]:
            r = ents["race"][0]
            p.update(grand_prix=r["grand_prix"], race_year=r.get("year"), race_id=r.get("race_id"),
                     race_exists=r.get("exists"))
            if r.get("circuit_id") and "circuit_id" not in p:
                p["circuit_id"] = r["circuit_id"]
        if "season" in use and ents["season"]:
            s = ents["season"][0]
            p.update(year_from=s["year_from"], year_to=s["year_to"], season_kind=s["kind"])
            if s["year_from"] is not None and s["year_from"] == s["year_to"]:
                p["year"] = s["year_from"]
        return p

    @staticmethod
    def _prefill(ents: dict, hints: dict) -> dict:
        """What the prediction view should pre-fill (anything absent stays a grey default)."""
        out = {"driver": ents["driver"][0] if ents["driver"] else None,
               "constructor": ents["constructor"][0] if ents["constructor"] else None,
               "race": ents["race"][0] if ents["race"] else None,
               "circuit": ents["circuit"][0] if ents["circuit"] else None,
               "season": ents["season"][0] if ents["season"] else None}
        out["features"] = dict(hints)                   # grid / quali_pos / front_row / pit_lane_start
        out["missing"] = [k for k in ("driver", "race") if out[k] is None]
        return out
