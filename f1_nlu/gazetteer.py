"""Gazetteer: the names the extractor can recognise, built from the Milestone 1 CSVs.

Reads drivers.csv, constructors.csv, circuits.csv, races.csv and (optionally) results.csv
from a data directory.  results.csv is only used for two numbers per entity (how many
entries, which seasons were active) that help resolve names such as 'Hamilton'
(Lewis vs Duncan).  The knowledge graph is NOT touched: names and ids come from the same
CSVs the graph was loaded from.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import pandas as pd

from .aliases import (CIRCUIT_ALIASES, CIRCUIT_GENERIC, CONSTRUCTOR_ALIASES,
                      CONSTRUCTOR_GENERIC, DRIVER_NICKNAMES)
from .text import compact, norm_phrase


@dataclass
class EntityRecord:
    type: str                      # driver | constructor | circuit | gp
    id: object                     # driverId / constructorId / circuitId / GP name
    name: str
    surfaces: set = field(default_factory=set)
    first_year: int | None = None
    last_year: int | None = None
    entries: int = 0               # number of result rows (prominence)
    extra: dict = field(default_factory=dict)

    def active_in(self, year_from: int | None, year_to: int | None) -> bool:
        if self.first_year is None or self.last_year is None:
            return True
        lo = year_from if year_from is not None else -10**9
        hi = year_to if year_to is not None else 10**9
        return self.first_year <= hi and self.last_year >= lo


def _read(data_dir: str, name: str, required: bool = True):
    path = os.path.join(data_dir, name)
    if not os.path.exists(path):
        if required:
            raise FileNotFoundError(f"{path} not found (set F1_DATA_DIR to the Milestone 1 CSV folder)")
        return None
    return pd.read_csv(path, na_values=["\\N"], keep_default_na=True, encoding="utf-8")


class Gazetteer:
    def __init__(self):
        self.records: list[EntityRecord] = []
        self.index: dict[str, list[EntityRecord]] = {}
        self.max_ngram = 1
        self.race_lookup: dict[tuple[str, int], dict] = {}   # (gp name, year) -> {race_id, circuit_id}
        self.gp_years: dict[str, list[int]] = {}
        self.min_year = 1950
        self.max_year = 2024
        self.drivers_by_id: dict[int, EntityRecord] = {}

    # ------------------------------------------------------------------ building
    def _add(self, rec: EntityRecord, surfaces):
        for s in surfaces:
            s = norm_phrase(s)
            if not s:
                continue
            rec.surfaces.add(s)
        for s in rec.surfaces:
            for key in {s, s.replace(" ", "")}:
                bucket = self.index.setdefault(key, [])
                if rec not in bucket:
                    bucket.append(rec)
            self.max_ngram = max(self.max_ngram, len(s.split()))

    @classmethod
    def from_csv_dir(cls, data_dir: str) -> "Gazetteer":
        g = cls()
        drivers = _read(data_dir, "drivers.csv")
        constructors = _read(data_dir, "constructors.csv")
        circuits = _read(data_dir, "circuits.csv")
        races = _read(data_dir, "races.csv")
        results = _read(data_dir, "results.csv", required=False)

        g.min_year, g.max_year = int(races["year"].min()), int(races["year"].max())
        race_year = races.set_index("raceId")["year"]

        d_stats = c_stats = None
        if results is not None:
            res = results[["raceId", "driverId", "constructorId"]].copy()
            res["year"] = res["raceId"].map(race_year)
            d_stats = res.groupby("driverId")["year"].agg(["min", "max", "size"])
            c_stats = res.groupby("constructorId")["year"].agg(["min", "max", "size"])

        def stats(df, key):
            if df is not None and key in df.index:
                r = df.loc[key]
                return int(r["min"]), int(r["max"]), int(r["size"])
            return None, None, 0

        # ---- drivers
        for r in drivers.itertuples(index=False):
            fn, sn = str(r.forename), str(r.surname)
            full = f"{fn} {sn}"
            fy, ly, n = stats(d_stats, r.driverId)
            rec = EntityRecord("driver", int(r.driverId), full, first_year=fy, last_year=ly, entries=n,
                               extra={"forename": fn, "surname": sn, "nationality": getattr(r, "nationality", None),
                                      "code": getattr(r, "code", None)})
            g._add(rec, [full, sn])
            g.records.append(rec)
            g.drivers_by_id[rec.id] = rec
        by_name = {(norm_phrase(d.extra["forename"]), norm_phrase(d.extra["surname"])): d
                   for d in g.drivers_by_id.values()}
        for nick, (fn, sn) in DRIVER_NICKNAMES.items():
            rec = by_name.get((norm_phrase(fn), norm_phrase(sn)))
            if rec is not None:
                g._add(rec, [nick])

        # ---- constructors
        for r in constructors.itertuples(index=False):
            name = str(r.name)
            fy, ly, n = stats(c_stats, r.constructorId)
            rec = EntityRecord("constructor", int(r.constructorId), name, first_year=fy, last_year=ly,
                               entries=n, extra={"ref": getattr(r, "constructorRef", None),
                                                 "nationality": getattr(r, "nationality", None)})
            full = norm_phrase(name)
            short = " ".join(t for t in full.split() if t not in CONSTRUCTOR_GENERIC)
            surf = [full]
            if short:
                surf.append(short)
            surf += CONSTRUCTOR_ALIASES.get(getattr(r, "constructorRef", ""), [])
            g._add(rec, surf)
            g.records.append(rec)

        # ---- circuits
        for r in circuits.itertuples(index=False):
            name = str(r.name)
            rec = EntityRecord("circuit", int(r.circuitId), name,
                               extra={"location": getattr(r, "location", None),
                                      "country": getattr(r, "country", None),
                                      "ref": getattr(r, "circuitRef", None)})
            full = norm_phrase(name)
            short = " ".join(t for t in full.split() if t not in CIRCUIT_GENERIC)
            surf = [full, short, getattr(r, "location", "") or "", str(getattr(r, "circuitRef", "")).replace("_", " ")]
            surf += CIRCUIT_ALIASES.get(getattr(r, "circuitRef", ""), [])
            g._add(rec, [s for s in surf if isinstance(s, str) and s.strip()])
            g.records.append(rec)

        # ---- grands prix (race names) and the (name, year) -> raceId lookup
        for name, grp in races.groupby("name"):
            years = sorted(int(y) for y in grp["year"].unique())
            rec = EntityRecord("gp", name, name, first_year=years[0], last_year=years[-1], entries=len(grp))
            base = norm_phrase(name)                       # 'german grand prix'
            stem = base.replace(" grand prix", "")         # 'german'
            surf = [base, f"{stem} gp", f"grand prix of {stem}"]
            if stem in ("united states", "usa", "us"):
                surf += ["us grand prix", "usa grand prix", "us gp", "usa gp"]
            g._add(rec, surf)
            g.records.append(rec)
            g.gp_years[name] = years
        for r in races.itertuples(index=False):
            g.race_lookup[(str(r.name), int(r.year))] = {
                "race_id": int(r.raceId), "circuit_id": int(r.circuitId),
                "round": int(r.round) if pd.notna(r.round) else None,
                "date": str(getattr(r, "date", "")) if hasattr(r, "date") else None}
        return g

    # ------------------------------------------------------------------ lookups
    def find(self, ent_type: str, ent_id) -> EntityRecord | None:
        if not hasattr(self, "_by_id"):
            self._by_id = {(r.type, r.id): r for r in self.records}
        return self._by_id.get((ent_type, ent_id))

    def lookup(self, norm_tokens: list[str]) -> list[EntityRecord]:
        spaced = " ".join(norm_tokens)
        hit = self.index.get(spaced)
        if hit is None and len(norm_tokens) > 1:
            hit = self.index.get("".join(norm_tokens))
        if hit is None and len(norm_tokens) == 1:
            hit = self.index.get(norm_tokens[0])
        return hit or []

    def single_token_keys(self, types=("driver", "constructor", "circuit")) -> dict[str, EntityRecord]:
        out = {}
        for key, recs in self.index.items():
            if " " in key:
                continue
            for r in recs:
                if r.type in types and (r.type != "driver" or r.entries >= 20):
                    out.setdefault(key, r)
        return out
