"""Offline test bed: the Milestone 2 knowledge graph loaded into FalkorDB (embedded, pip-installable).

Neo4j itself cannot be installed everywhere (CI, a laptop without Docker), so the templates are
also exercised on FalkorDB, which speaks openCypher.  The loader follows the Milestone 2 schema
exactly (labels, relationship types and directions, property names and types, missing values
omitted), so a template that runs here and returns the right numbers runs on Neo4j too.
The real app uses f1_graph.executor.Neo4jExecutor.

    pip install falkordblite
    ex = build_falkor_kg("/path/to/csvs", "/tmp/f1kg.db")
"""
from __future__ import annotations

import os

import pandas as pd

from f1_graph.executor import plain

INT = int
FLOAT = float

NODE_SPECS = {
    # label: (csv, key, {csv column: (property, type)})
    "Driver": ("drivers", "driverId", {"driverId": ("driverId", INT), "driverRef": ("driverRef", str), "number": ("number", INT),
                                      "code": ("code", str), "forename": ("forename", str), "surname": ("surname", str),
                                      "dob": ("dob", "date"), "nationality": ("nationality", str)}),
    "Constructor": ("constructors", "constructorId", {"constructorId": ("constructorId", INT), "constructorRef": ("constructorRef", str),
                                                      "name": ("constructor_name", str), "nationality": ("constructor_nationality", str)}),
    "Circuit": ("circuits", "circuitId", {"circuitId": ("circuitId", INT), "circuitRef": ("circuitRef", str), "name": ("circuit_name", str),
                                          "location": ("circuit_loc", str), "country": ("circuit_country", str), "lat": ("lat", FLOAT),
                                          "lng": ("lng", FLOAT), "alt": ("alt", INT)}),
    "Season": ("seasons", "year", {"year": ("year", INT)}),
    "Status": ("status", "statusId", {"statusId": ("statusId", INT), "status": ("status", str)}),
    "Race": ("races", "raceId", {"raceId": ("raceId", INT), "year": ("year", INT), "round": ("round", INT), "name": ("name", str),
                                 "date": ("date", "date"), "time": ("time", str)}),
    "Result": ("results", "resultId", {"resultId": ("resultId", INT), "number": ("number", INT), "grid": ("grid", INT),
                                       "position": ("position", INT), "positionText": ("positionText", str),
                                       "positionOrder": ("positionOrder", INT), "points": ("points", FLOAT), "laps": ("laps", INT),
                                       "time": ("time", str), "milliseconds": ("milliseconds", INT), "fastestLap": ("fastestLap", INT),
                                       "rank": ("rank", INT), "fastestLapTime": ("fastestLapTime", str),
                                       "fastestLapSpeed": ("fastestLapSpeed", FLOAT)}),
    "Qualifying": ("qualifying", "qualifyId", {"qualifyId": ("qualifyId", INT), "number": ("number", INT), "position": ("position", INT),
                                               "q1": ("q1", str), "q2": ("q2", str), "q3": ("q3", str)}),
    "PitStop": ("pit_stops", "eventId", {"stop": ("stop", INT), "lap": ("lap", INT), "time": ("time", str),
                                         "duration": ("duration", str), "milliseconds": ("milliseconds", INT)}),
}
REL_SPECS = [
    # (from label, from key col, rel, to label, to key, to key col, csv of from)
    ("Race", "raceId", "AT_CIRCUIT", "Circuit", "circuitId", "circuitId", "races"),
    ("Race", "raceId", "IN_SEASON", "Season", "year", "year", "races"),
    ("Result", "resultId", "FOR_RACE", "Race", "raceId", "raceId", "results"),
    ("Result", "resultId", "BY_DRIVER", "Driver", "driverId", "driverId", "results"),
    ("Result", "resultId", "FOR_CONSTRUCTOR", "Constructor", "constructorId", "constructorId", "results"),
    ("Result", "resultId", "HAS_STATUS", "Status", "statusId", "statusId", "results"),
    ("Qualifying", "qualifyId", "FOR_RACE", "Race", "raceId", "raceId", "qualifying"),
    ("Qualifying", "qualifyId", "BY_DRIVER", "Driver", "driverId", "driverId", "qualifying"),
    ("Qualifying", "qualifyId", "FOR_CONSTRUCTOR", "Constructor", "constructorId", "constructorId", "qualifying"),
    ("PitStop", "eventId", "FOR_RACE", "Race", "raceId", "raceId", "pit_stops"),
    ("PitStop", "eventId", "BY_DRIVER", "Driver", "driverId", "driverId", "pit_stops"),
]


def _csv(data_dir, name):
    df = pd.read_csv(os.path.join(data_dir, f"{name}.csv"), dtype=str, keep_default_na=False)
    df = df.replace({r"\N": None, "": None})
    if name == "pit_stops":
        df["eventId"] = df["raceId"] + ":" + df["driverId"] + ":" + df["stop"]
    return df


def _conv(v, typ):
    if v is None:
        return None
    if typ is INT:
        return int(float(v))
    if typ is FLOAT:
        return float(v)
    return str(v)


class FalkorExecutor:
    name = "falkordb"

    def __init__(self, graph):
        self.g = graph

    def run(self, cypher, params):
        res = self.g.query(cypher, {k: plain(v) for k, v in params.items()})
        cols = [h[1] if isinstance(h, (list, tuple)) else h for h in res.header]
        rows = [{c: self._val(v) for c, v in zip(cols, r)} for r in res.result_set]
        return cols, rows

    def _val(self, v):
        if isinstance(v, list):
            return [self._val(x) for x in v]
        return plain(v)

    def graph(self, cypher, params):
        res = self.g.query(cypher, {k: plain(v) for k, v in params.items()})
        nodes, edges = {}, {}

        def add_node(n):
            nodes[n.id] = {"id": n.id, "labels": list(n.labels or []), "props": plain(dict(n.properties))}

        def add_edge(e):
            edges[e.id] = {"id": e.id, "type": e.relation, "start": e.src_node, "end": e.dest_node,
                           "props": plain(dict(e.properties))}

        for row in res.result_set:
            for v in row:
                if v is None:
                    continue
                if hasattr(v, "nodes") and callable(v.nodes):           # Path
                    for n in v.nodes():
                        add_node(n)
                    for e in v.edges():
                        add_edge(e)
                elif hasattr(v, "relation"):
                    add_edge(v)
                elif hasattr(v, "labels"):
                    add_node(v)
        return {"nodes": list(nodes.values()), "edges": list(edges.values())}


def build_falkor_kg(data_dir: str, db_path: str, graph_name: str = "f1", rebuild: bool = False) -> FalkorExecutor:
    from redislite.falkordb_client import FalkorDB
    db = FalkorDB(db_path)
    g = db.select_graph(graph_name)
    try:
        n = g.query("MATCH (n) RETURN count(n)").result_set[0][0]
    except Exception:
        n = 0
    if n and not rebuild:
        return FalkorExecutor(g)
    if n:
        g.delete()
        g = db.select_graph(graph_name)

    for label, (csv, key, cols) in NODE_SPECS.items():
        g.query(f"CREATE INDEX FOR (n:{label}) ON (n.{key})")
        df = _csv(data_dir, csv)
        rows = []
        for r in df.to_dict("records"):
            props, dates = {}, {}
            if label == "PitStop":
                props["eventId"] = r["eventId"]
            for c, (prop, typ) in cols.items():
                v = r.get(c)
                if v is None:
                    continue
                if typ == "date":
                    dates[prop] = v
                else:
                    props[prop] = _conv(v, typ)
            rows.append({"p": props, "dob": dates.get("dob"), "date": dates.get("date")})
        for i in range(0, len(rows), 2000):
            g.query(f"UNWIND $rows AS row CREATE (n:{label}) SET n = row.p", {"rows": rows[i:i + 2000]})
        if label == "Driver":
            dob = [{"k": r["p"]["driverId"], "d": r["dob"]} for r in rows if r["dob"]]
            g.query("UNWIND $rows AS row MATCH (n:Driver {driverId: row.k}) SET n.dob = date(row.d)", {"rows": dob})
        if label == "Race":
            ds = [{"k": r["p"]["raceId"], "d": r["date"]} for r in rows if r["date"]]
            g.query("UNWIND $rows AS row MATCH (n:Race {raceId: row.k}) SET n.date = date(row.d)", {"rows": ds})

    for fl, fk, rel, tl, tk, tcol, csv in REL_SPECS:
        df = _csv(data_dir, csv)
        pairs = [{"a": (r[fk] if fl == "PitStop" else int(r[fk])), "b": int(r[tcol])}
                 for r in df.to_dict("records") if r.get(tcol) is not None]
        for i in range(0, len(pairs), 5000):
            g.query(f"UNWIND $rows AS row MATCH (a:{fl} {{{fk}: row.a}}) MATCH (b:{tl} {{{tk}: row.b}}) CREATE (a)-[:{rel}]->(b)",
                    {"rows": pairs[i:i + 5000]})
    return FalkorExecutor(g)


def counts(ex: FalkorExecutor) -> tuple[int, int]:
    n = ex.g.query("MATCH (n) RETURN count(n)").result_set[0][0]
    r = ex.g.query("MATCH ()-[r]->() RETURN count(r)").result_set[0][0]
    return n, r
