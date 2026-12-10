"""Run Cypher against Neo4j and turn results into plain Python (rows and node/edge tables).

Connection settings, in this order:
  1. environment variables NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD, NEO4J_DATABASE (optional)
  2. a config.txt in the Milestone 2 format (URI=..., USERNAME=..., PASSWORD=..., DATABASE=...),
     path given by F1_NEO4J_CONFIG or ./config.txt.  Keep it out of git (it is in .gitignore).
"""
from __future__ import annotations

import os
from datetime import date, datetime


def read_config(path: str | None = None) -> dict:
    cfg = {}
    path = path or os.environ.get("F1_NEO4J_CONFIG", "config.txt")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if "=" in line and not line.strip().startswith("#"):
                    k, v = line.split("=", 1)
                    cfg[k.strip().upper()] = v.strip()
    for k in ("URI", "USERNAME", "PASSWORD", "DATABASE"):
        if os.environ.get(f"NEO4J_{k}"):
            cfg[k] = os.environ[f"NEO4J_{k}"]
    return cfg


def plain(v):
    """neo4j / numpy values -> JSON-friendly Python."""
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    if isinstance(v, dict):
        return {k: plain(x) for k, x in v.items()}
    if hasattr(v, "iso_format"):                  # neo4j.time.Date / DateTime
        return v.iso_format()
    if isinstance(v, (date, datetime)):
        return v.isoformat()
    if hasattr(v, "item"):                        # numpy scalar
        return v.item()
    return str(v)


def clean_params(params: dict) -> dict:
    return {k: plain(v) for k, v in params.items()}


class Neo4jExecutor:
    """Thin wrapper around the official neo4j driver."""

    name = "neo4j"

    def __init__(self, uri=None, user=None, password=None, database=None, config_path=None):
        from neo4j import GraphDatabase
        cfg = read_config(config_path)
        uri = uri or cfg.get("URI")
        user = user or cfg.get("USERNAME")
        password = password or cfg.get("PASSWORD")
        self.database = database or cfg.get("DATABASE") or None
        if not uri:
            raise RuntimeError("Neo4j connection not configured: set NEO4J_URI/NEO4J_USERNAME/NEO4J_PASSWORD or config.txt")
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    def run(self, cypher: str, params: dict) -> tuple[list[str], list[dict]]:
        with self.driver.session(database=self.database) as s:
            res = s.run(cypher, clean_params(params))
            keys = list(res.keys())
            rows = [{k: plain(rec[k]) for k in keys} for rec in res]
        return keys, rows

    def graph(self, cypher: str, params: dict) -> dict:
        with self.driver.session(database=self.database) as s:
            res = s.run(cypher, clean_params(params))
            g = res.graph()
            nodes = [{"id": n.element_id, "labels": sorted(n.labels), "props": plain(dict(n))} for n in g.nodes]
            edges = [{"id": r.element_id, "type": r.type, "start": r.start_node.element_id,
                      "end": r.end_node.element_id, "props": plain(dict(r))} for r in g.relationships]
        return {"nodes": nodes, "edges": edges}


# ------------------------------------------------------------------ subgraph presentation
def node_caption(n: dict) -> str:
    p, label = n["props"], (n["labels"] or ["?"])[0]
    if label == "Driver":
        return f"{p.get('forename', '')} {p.get('surname', '')}".strip()
    if label == "Constructor":
        return p.get("constructor_name", "?")
    if label == "Circuit":
        return p.get("circuit_name", "?")
    if label == "Race":
        return f"{p.get('name', '?')} {p.get('year', '')}".strip()
    if label == "Season":
        return str(p.get("year"))
    if label == "Status":
        return p.get("status", "?")
    if label == "Result":
        return f"Result P{p.get('positionOrder')} (grid {p.get('grid')})"
    if label == "Qualifying":
        return f"Qualifying P{p.get('position')}"
    if label == "PitStop":
        return f"Pit stop {p.get('stop')} (lap {p.get('lap')}, {p.get('duration')})"
    return label


KEY_PROP = {"Driver": "driverId", "Constructor": "constructorId", "Circuit": "circuitId", "Race": "raceId",
            "Season": "year", "Status": "statusId", "Result": "resultId", "Qualifying": "qualifyId", "PitStop": "eventId"}


def present_graph(g: dict) -> dict:
    """Node table, edge table and relationship statements such as (Result)-[:BY_DRIVER]->(Driver)."""
    by_id = {n["id"]: n for n in g["nodes"]}
    nodes = []
    for n in g["nodes"]:
        label = (n["labels"] or ["?"])[0]
        nodes.append({"id": n["id"], "label": label, "key": f"{KEY_PROP.get(label, 'id')}={n['props'].get(KEY_PROP.get(label, ''), '')}",
                      "caption": node_caption(n), "properties": n["props"]})
    edges, statements, patterns = [], [], set()
    for e in g["edges"]:
        a, b = by_id.get(e["start"]), by_id.get(e["end"])
        if not a or not b:
            continue
        la, lb = (a["labels"] or ["?"])[0], (b["labels"] or ["?"])[0]
        edges.append({"source": node_caption(a), "source_label": la, "type": e["type"],
                      "target": node_caption(b), "target_label": lb, "source_id": a["id"], "target_id": b["id"]})
        statements.append(f"({la} {{{node_caption(a)}}})-[:{e['type']}]->({lb} {{{node_caption(b)}}})")
        patterns.add(f"({la})-[:{e['type']}]->({lb})")
    return {"nodes": nodes, "edges": edges, "statements": statements, "patterns": sorted(patterns)}
