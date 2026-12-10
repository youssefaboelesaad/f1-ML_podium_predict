"""Entity extraction (Section 1.b): drivers, constructors, circuits, races and seasons.

Deterministic and traceable: every entity says which text span it came from and how it was
resolved (full_name / unique / season / prominence / alias / fuzzy).  Nothing is guessed:
a name that matches several records and cannot be narrowed down becomes a clarification
question instead of an entity.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .aliases import COLLISION_WORDS, F1_VOCAB
from .gazetteer import EntityRecord, Gazetteer
from .text import Token, tokenize

SLOTS = ("driver", "constructor", "circuit", "race", "season")

_YEAR = r"(?:19\d{2}|20\d{2})"
_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
             "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10}

CONSTRUCTOR_CUES = {"team", "constructor", "constructors", "car", "cars", "scuderia"}
DRIVER_CUES = {"driver", "drivers", "pilot", "teammate", "teammates"}
CIRCUIT_CUES = {"circuit", "track"}


@dataclass
class Extraction:
    text: str
    entities: dict = field(default_factory=lambda: {s: [] for s in SLOTS})
    clarifications: list = field(default_factory=list)
    spans: list = field(default_factory=list)          # [{"start","end","type"}] for masking
    pronouns: set = field(default_factory=set)
    prediction_hints: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)

    def counts(self) -> dict:
        c = {s: len(v) for s, v in self.entities.items()}
        c["ambiguous"] = len(self.clarifications)
        return c

    def mentioned_slots(self) -> set:
        return {s for s, v in self.entities.items() if v} | {c["slot"] for c in self.clarifications}


class EntityExtractor:
    def __init__(self, gazetteer: Gazetteer, dominance_ratio: float = 10.0, fuzzy: bool = True):
        self.g = gazetteer
        self.dominance_ratio = dominance_ratio
        self.fuzzy = fuzzy
        self._fuzzy_keys = gazetteer.single_token_keys() if fuzzy else {}

    # ================================================================== public API
    def extract(self, text: str) -> Extraction:
        ex = Extraction(text)
        tokens = tokenize(text)
        seasons, lone_years = self._parse_seasons(text, tokens)
        season_ctx = self._season_context(seasons, lone_years)

        matches = self._match(tokens)
        matches += self._fuzzy_matches(tokens, matches)
        matches.sort(key=lambda m: m["i"])

        gp_matches = []
        for m in matches:
            ent_type, payload = self._resolve(m, tokens, season_ctx, ex)
            if ent_type is None:
                continue
            span = {"start": tokens[m["i"]].start, "end": tokens[m["j"] - 1].end, "type": ent_type}
            ex.spans.append(span)
            if ent_type == "race":
                gp_matches.append((m, payload))
            else:
                self._add_unique(ex.entities[ent_type], payload)

        self._bind_years_to_races(ex, tokens, gp_matches, lone_years, seasons)
        for s in seasons:
            ex.entities["season"].append(s)
            ex.spans.append({"start": s["span"][0], "end": s["span"][1], "type": "season"})
        self._pronouns(ex)
        ex.prediction_hints = self._prediction_hints(text)
        return ex

    def entity_from_id(self, ent_type: str, ent_id, text: str = "", how: str = "clarification"):
        """Build an entity dict from a known record (used when the user answers a clarification)."""
        rec = self.g.find(ent_type, ent_id)
        if rec is None:
            return None
        return self._entity(rec, text or rec.name, how, {"fuzzy": False})[1]

    def rebind_race(self, race: dict, year: int) -> dict:
        """'And in 2020?' after a race question: same Grand Prix, new year."""
        race = dict(race, year=year, race_id=None, circuit_id=None, exists=False)
        hit = self.g.race_lookup.get((race["grand_prix"], year))
        if hit:
            race.update(race_id=hit["race_id"], circuit_id=hit["circuit_id"], exists=True, date=hit.get("date"))
        return race

    # ================================================================== seasons
    def _parse_seasons(self, text: str, tokens: list[Token]):
        low = text.lower()
        consumed: list[tuple[int, int]] = []
        seasons: list[dict] = []

        def free(m):
            return not any(m.start() < e and m.end() > s for s, e in consumed)

        def add(m, y_from, y_to, kind):
            consumed.append((m.start(), m.end()))
            if y_from is not None and y_to is not None and y_from > y_to:
                y_from, y_to = y_to, y_from
            seasons.append(self._season(y_from, y_to, kind, m.group().strip(), (m.start(), m.end())))

        patterns = [
            (rf"\bbetween\s+({_YEAR})\s+(?:and|&)\s+({_YEAR})\b", lambda a, b: (int(a), int(b), "range")),
            (rf"\b({_YEAR})\s*(?:to|until|till|through|thru|[-–—])\s*({_YEAR})\b", lambda a, b: (int(a), int(b), "range")),
            (rf"\b(?:before|prior to|earlier than)\s+({_YEAR})\b", lambda a: (None, int(a) - 1, "before")),
            (rf"\b(?:after|post)\s+({_YEAR})\b", lambda a: (int(a) + 1, None, "after")),
            (rf"\b(?:since|from)\s+({_YEAR})\b", lambda a: (int(a), None, "since")),
            (rf"\b(?:until|till|up to|through)\s+({_YEAR})\b", lambda a: (None, int(a), "until")),
            (r"\b(?:the\s+)?((?:19|20)\d0)'?s\b", lambda a: (int(a), int(a) + 9, "decade")),
            (r"\bthe\s+(\d0)'?s\b", lambda a: (self._two_digit_decade(a), self._two_digit_decade(a) + 9, "decade")),
        ]
        for pat, fn in patterns:
            for m in re.finditer(pat, low):
                if free(m):
                    add(m, *fn(*m.groups()))

        lone = []
        for m in re.finditer(rf"\b{_YEAR}\b", low):
            if free(m):
                lone.append({"year": int(m.group()), "start": m.start(), "end": m.end()})
        return seasons, lone

    @staticmethod
    def _two_digit_decade(s: str) -> int:
        d = int(s)
        return 1900 + d if d >= 50 else 2000 + d

    def _season(self, y_from, y_to, kind, text, span, years=None):
        in_ds = (y_from is None or y_from <= self.g.max_year) and (y_to is None or y_to >= self.g.min_year)
        out = {"type": "season", "year_from": y_from, "year_to": y_to, "kind": kind, "text": text,
               "span": span, "in_dataset": bool(in_ds)}
        if years:
            out["years"] = years
        return out

    @staticmethod
    def _season_context(seasons, lone_years):
        ys = [s["year_from"] for s in seasons if s["year_from"]] + [s["year_to"] for s in seasons if s["year_to"]]
        ys += [l["year"] for l in lone_years]
        if not ys:
            return (None, None)
        lo = min(ys) if not any(s["kind"] in ("before", "until") for s in seasons) else None
        hi = max(ys) if not any(s["kind"] in ("after", "since") for s in seasons) else None
        return (lo, hi)

    # ================================================================== matching
    def _match(self, tokens: list[Token]) -> list[dict]:
        out, i, n = [], 0, len(tokens)
        while i < n:
            found = None
            for L in range(min(self.g.max_ngram, n - i), 0, -1):
                window = tokens[i:i + L]
                if all(t.norm.isdigit() for t in window):
                    continue
                recs = self.g.lookup([t.norm for t in window])
                if L == 1:
                    recs = self._filter_single(window[0], recs)
                if recs:
                    found = {"i": i, "j": i + L, "recs": recs, "fuzzy": False}
                    break
            if found:
                out.append(found)
                i = found["j"]
            else:
                i += 1
        return out

    @staticmethod
    def _filter_single(tok: Token, recs: list[EntityRecord]):
        if tok.norm in COLLISION_WORDS and (not tok.is_capitalised or tok.index == 0):
            recs = [r for r in recs if r.type not in ("driver",)]
        return recs

    def _fuzzy_matches(self, tokens: list[Token], matches: list[dict]) -> list[dict]:
        if not self.fuzzy:
            return []
        covered = {k for m in matches for k in range(m["i"], m["j"])}
        keys = list(self._fuzzy_keys)
        out = []
        for t in tokens:
            if t.index in covered or len(t.norm) < 6 or t.norm.isdigit():
                continue
            if t.norm in ENGLISH_STOP_WORDS or t.norm in F1_VOCAB or t.norm in self.g.index:
                continue
            near = [k for k in difflib.get_close_matches(t.norm, keys, n=3, cutoff=0.86) if k[0] == t.norm[0]]
            if near:
                out.append({"i": t.index, "j": t.index + 1, "recs": list(self.g.index[near[0]]),
                            "fuzzy": True, "matched_as": near[0]})
        return out

    # ================================================================== resolution
    def _resolve(self, m, tokens, season_ctx, ex: Extraction):
        recs: list[EntityRecord] = m["recs"]
        text = " ".join(t.raw for t in tokens[m["i"]:m["j"]])
        by_type: dict[str, list[EntityRecord]] = {}
        for r in recs:
            by_type.setdefault(r.type, []).append(r)

        # ---- choose the entity type when the same words fit several types
        if len(by_type) > 1:
            chosen = self._choose_type(by_type, tokens, m)
            if chosen is None:
                ex.clarifications.append(self._type_question(text, by_type))
                return None, None
            by_type = {chosen: by_type[chosen]}
        ent_type, cands = next(iter(by_type.items()))

        # ---- choose the record inside the type
        how = "full_name" if " " in " ".join(t.norm for t in tokens[m["i"]:m["j"]]) else "unique"
        if m["fuzzy"]:
            how = "fuzzy"
        if len(cands) > 1:
            lo, hi = season_ctx
            narrowed = [c for c in cands if c.active_in(lo, hi)] if (lo or hi) else cands
            if len(narrowed) == 1:
                cands, how = narrowed, "season"
            else:
                cands = narrowed or cands
                top = self._dominant(cands)
                if top is None:
                    ex.clarifications.append(self._ambiguity(ent_type, text, cands))
                    return None, None
                cands, how = [top], "prominence"
        rec = cands[0]
        if how == "unique" and rec.type == "driver" and text.lower() != rec.name.lower() and \
                text.lower() not in rec.extra.get("surname", "").lower():
            how = "alias"
        return self._entity(rec, text, how, m)

    def _choose_type(self, by_type, tokens, m):
        before = {t.norm for t in tokens[max(0, m["i"] - 3):m["i"]]}
        after = {t.norm for t in tokens[m["j"]:m["j"] + 2]}
        ctx = before | after
        if "gp" in by_type and "circuit" in by_type:
            return "gp"                                  # '<name> grand prix' already beat the circuit
        if "circuit" in by_type and len(by_type) > 1 and not (ctx & CIRCUIT_CUES):
            by_type.pop("circuit")                       # 'Red Bull' = the team, unless 'circuit/track' is said
            if len(by_type) == 1:
                return next(iter(by_type))
        for typ, cues in (("constructor", CONSTRUCTOR_CUES), ("driver", DRIVER_CUES), ("circuit", CIRCUIT_CUES)):
            if typ in by_type and ctx & cues:
                return typ
        power = {t: max(r.entries for r in rs) for t, rs in by_type.items() if t in ("driver", "constructor")}
        if len(power) == len(by_type) and len(power) > 1:
            ranked = sorted(power.items(), key=lambda kv: kv[1], reverse=True)
            if ranked[0][1] >= self.dominance_ratio * max(ranked[1][1], 1):
                return ranked[0][0]
            return None
        return None if len(by_type) > 1 else next(iter(by_type))

    def _dominant(self, cands: list[EntityRecord]):
        ranked = sorted(cands, key=lambda r: r.entries, reverse=True)
        if len(ranked) >= 2 and ranked[0].entries > 0 and \
                ranked[0].entries >= self.dominance_ratio * max(ranked[1].entries, 1):
            return ranked[0]
        return None

    @staticmethod
    def _years(rec: EntityRecord) -> str:
        return f"{rec.first_year}–{rec.last_year}" if rec.first_year else ""

    def _ambiguity(self, ent_type, text, cands):
        names = [f"{c.name} ({self._years(c)})" if self._years(c) else c.name for c in cands[:6]]
        q = f"Which {text} do you mean: " + ", ".join(names[:-1]) + f" or {names[-1]}?"
        return {"slot": ent_type, "reason": "ambiguous", "text": text, "question": q,
                "candidates": [{"id": c.id, "name": c.name, "years": self._years(c)} for c in cands[:6]]}

    def _type_question(self, text, by_type):
        opts = []
        for typ, rs in by_type.items():
            opts.append(f"the {typ} {rs[0].name}" if len(rs) == 1 else f"a {typ} called {text}")
        return {"slot": "driver" if "driver" in by_type else next(iter(by_type)), "reason": "ambiguous_type",
                "text": text, "question": f"By \"{text}\" do you mean " + " or ".join(opts) + "?",
                "candidates": [{"id": r.id, "name": r.name, "type": t} for t, rs in by_type.items() for r in rs[:3]]}

    def _entity(self, rec: EntityRecord, text: str, how: str, m) -> tuple[str, dict]:
        base = {"text": text, "resolved_by": how}
        if m.get("fuzzy"):
            base["matched_as"] = m.get("matched_as")
        if rec.type == "driver":
            return "driver", {"type": "driver", "id": rec.id, "name": rec.name,
                              "surname": rec.extra["surname"], **base}
        if rec.type == "constructor":
            return "constructor", {"type": "constructor", "id": rec.id, "name": rec.name, **base}
        if rec.type == "circuit":
            return "circuit", {"type": "circuit", "id": rec.id, "name": rec.name,
                               "location": rec.extra.get("location"), **base}
        return "race", {"type": "race", "grand_prix": rec.name, "year": None, "race_id": None,
                        "circuit_id": None, "exists": None, **base}

    # ================================================================== races = GP + year
    def _bind_years_to_races(self, ex, tokens, gp_matches, lone_years, seasons):
        by_tok = {t.start: t.index for t in tokens}
        free = [dict(l, tok=by_tok.get(l["start"])) for l in lone_years]
        for m, ent in gp_matches:
            year = None
            for l in free:
                k = l["tok"]
                if k is None:
                    continue
                before_ok = k == m["i"] - 1 or (k == m["i"] - 2 and tokens[m["i"] - 1].norm in ("the", "in"))
                after_ok = k == m["j"] or (k == m["j"] + 1 and tokens[m["j"]].norm in ("in", "of", "for"))
                if before_ok or after_ok:
                    year = l
                    break
            if year is None and len(gp_matches) == 1 and len(free) == 1:
                year = free[0]
            if year is not None:
                free.remove(year)
                ent["year"] = year["year"]
                ent["span"] = (year["start"], year["end"])
                ex.spans.append({"start": year["start"], "end": year["end"], "type": "race"})
                hit = self.g.race_lookup.get((ent["grand_prix"], year["year"]))
                ent["exists"] = hit is not None
                if hit:
                    ent["race_id"], ent["circuit_id"] = hit["race_id"], hit["circuit_id"]
                    ent["date"] = hit.get("date")
            self._add_unique(ex.entities["race"], ent)
        # remaining lone years become one season entity
        if free:
            ys = sorted(l["year"] for l in free)
            kind = "single" if len(ys) == 1 else "list"
            text = ", ".join(str(y) for y in ys)
            seasons.append(self._season(ys[0], ys[-1], kind, text, (free[0]["start"], free[-1]["end"]),
                                        years=ys if kind == "list" else None))

    @staticmethod
    def _add_unique(bucket: list, ent: dict):
        key = ent.get("id", (ent.get("grand_prix"), ent.get("year")))
        if all(e.get("id", (e.get("grand_prix"), e.get("year"))) != key for e in bucket):
            bucket.append(ent)

    # ================================================================== pronouns
    @staticmethod
    def _pronouns(ex: Extraction):
        low = " " + ex.text.lower() + " "
        if re.search(r"\b(he|him|his|she|her|hers|that driver|the driver|same driver)\b", low):
            ex.pronouns.add("driver")
        if re.search(r"\b(that team|the team|same team|that constructor|the constructor)\b", low):
            ex.pronouns.add("constructor")
        if re.search(r"\b(they|them|their|theirs)\b", low):
            ex.pronouns.add("driver_or_constructor")
        if re.search(r"\b(there|that circuit|same circuit|that track|the circuit)\b", low):
            ex.pronouns.add("circuit")

    # ================================================================== prediction hints
    @staticmethod
    def _prediction_hints(text: str) -> dict:
        """Pre-race values the user typed (grid slot, qualifying slot, pole, front row)."""
        low = text.lower()
        hints: dict = {}
        ordw = "|".join(_ORDINALS)
        pos = rf"(?:p\s?(\d{{1,2}})\b|(\d{{1,2}})(?:st|nd|rd|th)\b|({ordw})\b|position\s+(\d{{1,2}})\b)"

        def num(m):
            for g in m.groups():
                if g:
                    return int(g) if g.isdigit() else _ORDINALS[g]

        m = re.search(rf"(?:start(?:s|ed|ing)?|grid(?:ded)?|line[sd]? up|lining up|from|on)\s+(?:from\s+|in\s+|on\s+|the\s+)?{pos}", low)
        if m and num(m):
            hints["grid"] = num(m)
        q = re.search(rf"qualif(?:y|ies|ied|ying)\s+(?:in\s+|on\s+|from\s+|the\s+)?{pos}", low)
        if q and num(q):
            hints["quali_pos"] = num(q)
        if re.search(r"\bpole\b", low):
            hints.setdefault("grid", 1)
            hints.setdefault("quali_pos", 1)
        if re.search(r"\bfront row\b", low):
            hints["front_row"] = True
        if re.search(r"\bpit[- ]?lane (?:start|starter)|from the pit ?lane\b", low):
            hints["pit_lane_start"] = True
        return hints
