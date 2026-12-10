"""Tests for the Cypher template library (Member 2).

Static checks always run.  The graph checks load the Milestone 2 graph into FalkorDB (falkordblite)
from the CSVs in F1_DATA_DIR and compare template answers with independent pandas computations;
they are skipped when either is unavailable.

    F1_DATA_DIR=/path/to/csvs pytest tests/test_templates.py -q
"""
import os
import re
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from f1_graph.retriever import Retriever, params_from_nlu  # noqa: E402
from f1_graph.router import select  # noqa: E402
from f1_graph.templates import PARAM_KEYS, T  # noqa: E402

LABELS = {"Driver", "Constructor", "Circuit", "Season", "Status", "Race", "Result", "Qualifying", "PitStop"}
RELS = {("Race", "AT_CIRCUIT", "Circuit"), ("Race", "IN_SEASON", "Season"), ("Result", "FOR_RACE", "Race"),
        ("Result", "BY_DRIVER", "Driver"), ("Result", "FOR_CONSTRUCTOR", "Constructor"), ("Result", "HAS_STATUS", "Status"),
        ("Qualifying", "FOR_RACE", "Race"), ("Qualifying", "BY_DRIVER", "Driver"), ("Qualifying", "FOR_CONSTRUCTOR", "Constructor"),
        ("PitStop", "FOR_RACE", "Race"), ("PitStop", "BY_DRIVER", "Driver")}
PROPS = {"driverId", "driverRef", "number", "code", "forename", "surname", "dob", "nationality", "constructorId",
         "constructorRef", "constructor_name", "constructor_nationality", "circuitId", "circuitRef", "circuit_name",
         "circuit_loc", "circuit_country", "lat", "lng", "alt", "year", "statusId", "status", "raceId", "round", "name",
         "date", "time", "resultId", "grid", "position", "positionText", "positionOrder", "points", "laps",
         "milliseconds", "fastestLap", "rank", "fastestLapTime", "fastestLapSpeed", "qualifyId", "q1", "q2", "q3",
         "eventId", "stop", "lap", "duration"}


# ---------------------------------------------------------------------------------------------- static
def _var_labels(cypher):
    """variable -> label from every '(v:Label' in the query."""
    return dict(re.findall(r"\((\w+):(\w+)", cypher))


@pytest.mark.parametrize("tid", sorted(T))
def test_schema_names_and_directions(tid):
    t = T[tid]
    for q in filter(None, [t.cypher, t.subgraph]):
        labels = set(re.findall(r"[(:](?<!\[):?\s*(?:\w+)?:([A-Z]\w+)[\s{)]", q)) | {l for _, l in re.findall(r"\((\w*):(\w+)", q)}
        assert labels <= LABELS, labels - LABELS
        vl = _var_labels(q)
        # (a)-[:REL]->(b) and (a)<-[:REL]-(b) with known labels must follow the Milestone 2 direction
        for a, rel, b in re.findall(r"\((\w*)(?::\w+)?[^()]*\)-\[:(\w+)\]->\((\w*)", q):
            la, lb = vl.get(a), vl.get(b)
            m = re.search(rf"\({a}:(\w+)", q) if a else None
            if la and lb:
                assert (la, rel, lb) in RELS, f"{tid}: ({la})-[:{rel}]->({lb})"
        for a, rel, b in re.findall(r"\((\w*)(?::\w+)?[^()]*\)<-\[:(\w+)\]-\((\w*)", q):
            la, lb = vl.get(a), vl.get(b)
            if la and lb:
                assert (lb, rel, la) in RELS, f"{tid}: ({lb})-[:{rel}]->({la})"
        assert set(re.findall(r"\[:(\w+)\]", q)) <= {r for _, r, _ in RELS}
        # properties read from graph variables (map literals such as x.driver are not graph properties)
        used_props = {p for v, p in re.findall(r"\b([a-z]\w*)\.(\w+)\b", q) if v in vl}
        unknown = {p for p in used_props if p not in PROPS}
        assert not unknown, f"{tid}: unknown properties {unknown}"


@pytest.mark.parametrize("tid", sorted(T))
def test_limit_or_aggregation_and_parameters(tid):
    q = T[tid].cypher.strip()
    last = q.splitlines()[-1].strip()
    ret = q[q.rfind("RETURN"):]
    aggregated = bool(re.search(r"\b(count|sum|avg|min|max|collect)\s*\(", ret))
    assert last.startswith("LIMIT") or aggregated, f"{tid} must end with LIMIT or an aggregation"
    for p in re.findall(r"\$(\w+)", q):
        assert p in PARAM_KEYS, f"{tid}: unknown parameter ${p}"
    assert "%s" not in q and "{0}" not in q


def test_ten_intents_and_hops():
    intents = {t.intent for t in T.values()}
    assert len(intents | {"podium_prediction", "out_of_scope"}) >= 10
    multi_hop = {t.intent for t in T.values() if "->Race->" in t.hops or "<-Result->Race->" in t.hops}
    assert len(multi_hop) >= 3
    multi_entity = [t.id for t in T.values() if sum(1 for r in t.requires for _ in [0]) >= 2 or "driver2_id" in t.cypher]
    assert len(multi_entity) >= 2


def test_router_examples():
    assert select("driver_performance", {"driver_id": 1}, "wins per season")[0] == "driver_by_season"
    assert select("driver_performance", {"driver_id": 1, "race_id": 5}, "")[0] == "driver_race_result"
    assert select("constructor_performance", {"year_from": 2018, "year_to": 2018}, "most engine failures")[0] == "constructor_failures"
    assert select("constructor_performance", {"year_from": 2014, "year_to": 2021}, "which team was most reliable")[0] == "constructor_reliability_ranking"
    assert select("head_to_head", {"driver_id": 1, "driver2_id": 2}, "Hamilton vs Verstappen: who has more wins?")[0] == "h2h_career"
    assert select("head_to_head", {"driver_id": 1, "driver2_id": 2}, "Who finished ahead more often")[0] == "h2h_shared_races"
    assert select("race_circuit_facts", {"race_id": 1}, "Who took pole at the race?")[0] == "race_grid"
    assert select("race_circuit_facts", {"circuit_id": 14}, "Who has won the most races at Monza?")[0] == "most_wins_at"
    assert select("race_circuit_facts", {"circuit_id": 14}, "How many races were held at Monza?")[0] == "race_count"
    assert select("race_circuit_facts", {"circuit_id": 14}, "Which races were held at Monza?")[0] == "race_list"
    assert select("season_history", {"year_from": 2021, "year_to": 2021, "year": 2021}, "who changed teams in 2021")[2] == {"y1": 2020, "y2": 2021}


def test_params_from_nlu_keeps_race_for_driver_question():
    nlu = {"status": "ready", "intent": "driver_performance", "params": {"driver_id": 1},
           "entities": {"driver": [{"id": 1, "name": "Lewis Hamilton"}], "constructor": [], "circuit": [],
                        "race": [{"grand_prix": "British Grand Prix", "year": 2021, "race_id": 1060, "circuit_id": 9, "exists": True}],
                        "season": []}}
    p = params_from_nlu(nlu)
    assert p["race_id"] == 1060 and p["driver_id"] == 1 and p["grand_prix"] is None


# ---------------------------------------------------------------------------------------------- graph
DATA = os.environ.get("F1_DATA_DIR")
falkor = pytest.importorskip("redislite", reason="falkordblite not installed") if DATA else None


@pytest.fixture(scope="module")
def kg():
    if not DATA:
        pytest.skip("F1_DATA_DIR not set")
    from falkor_kg import build_falkor_kg, counts
    ex = build_falkor_kg(DATA, os.environ.get("F1_FALKOR_DB", "/tmp/f1kg_test.db"))
    assert counts(ex) == (51113, 163510), "graph does not match the Milestone 2 counts"
    return Retriever(ex)


@pytest.fixture(scope="module")
def pdata():
    r = lambda n: pd.read_csv(os.path.join(DATA, f"{n}.csv"), na_values=[r"\N"])  # noqa: E731
    res = r("results").merge(r("races")[["raceId", "year", "circuitId", "name", "date"]], on="raceId")
    return {"res": res.merge(r("status"), on="statusId"), "pit": r("pit_stops"), "races": r("races")}


def test_every_template_runs(kg):
    sample = {"driver_id": 1, "driver2_id": 822, "constructor_id": 131, "circuit_id": 9, "race_id": 1060,
              "year_from": 2019, "year_to": 2019, "year": 2019, "y1": 2018, "y2": 2019, "grand_prix": None,
              "cutoff_date": "2021-07-18"}
    for tid in T:
        rr = kg.run_template(tid, dict(sample))
        assert rr.status in ("ok", "empty"), (tid, rr.error)


def test_driver_summary_matches_pandas(kg, pdata):
    rr = kg.run_template("driver_summary", {"driver_id": 1, "circuit_id": 9, "year_to": 2019})
    df = pdata["res"]
    d = df[(df.driverId == 1) & (df.circuitId == 9) & (df.year <= 2019)]
    row = rr.rows[0]
    assert row["Races"] == d.raceId.nunique()
    assert row["Wins"] == (d.position == 1).sum() == 6
    assert row["Podiums"] == (d.position <= 3).sum()
    assert abs(row["Points"] - d.points.sum()) < 1e-6


def test_constructor_reliability_matches_milestone2_rule(kg, pdata):
    rr = kg.run_template("constructor_summary", {"constructor_id": 3, "year_from": 2014, "year_to": 2021})
    df = pdata["res"]
    w = df[(df.constructorId == 3) & df.year.between(2014, 2021)]
    cls = (w.status.eq("Finished") | w.status.str.startswith("+")).sum()
    assert rr.rows[0]["Entries"] == len(w) and rr.rows[0]["Classified"] == cls
    assert abs(rr.rows[0]["Reliability"] - round(cls / len(w), 3)) < 1e-9


def test_teammates_match_milestone2_query3(kg, pdata):
    rr = kg.run_template("h2h_teammates", {"driver_id": 1, "driver2_id": 822})
    df = pdata["res"]
    a = df[df.driverId == 1].groupby(["raceId", "constructorId"]).positionOrder.min().rename("a")
    b = df[df.driverId == 822].groupby(["raceId", "constructorId"]).positionOrder.min().rename("b")
    m = pd.concat([a, b], axis=1, join="inner")
    row = rr.rows[0]
    assert row["Shared_Races"] == len(m)
    assert row["Driver_1_Ahead"] == (m.a < m.b).sum() and row["Driver_2_Ahead"] == (m.b < m.a).sum()


def test_team_changes_match_milestone2_query5(kg, pdata):
    rr = kg.run_template("team_changes", {"y1": 2020, "y2": 2021})
    df = pdata["res"]

    def primary(y):
        s = df[df.year == y].groupby(["driverId", "constructorId"]).size().rename("n").reset_index()
        s = s.sort_values(["driverId", "n", "constructorId"], ascending=[True, False, True])
        return s.drop_duplicates("driverId").set_index("driverId").constructorId
    a, b = primary(2020), primary(2021)
    both = a.index.intersection(b.index)
    assert len(rr.rows) == int((a[both] != b[both]).sum())


def test_race_and_positions(kg, pdata):
    assert kg.run_template("race_result", {"race_id": 1020}).rows[0]["Driver"] == "Max Verstappen"
    gained = kg.run_template("positions_gained", {"circuit_id": 14, "year": 2021}).rows[0]
    assert (gained["Driver"], gained["Places_Gained"]) == ("Valtteri Bottas", 16)
    stops = kg.run_template("driver_race_stops", {"driver_id": 830, "race_id": 1073})
    p = pdata["pit"]
    assert len(stops.rows) == len(p[(p.driverId == 830) & (p.raceId == 1073)])


def test_race_count_is_the_full_total_not_the_rows_shown(kg, pdata):
    """Integration finding: 'How many races were held at Monza?' was answered '10' from a truncated list."""
    races = pdata["races"]
    real = int((races.circuitId == 14).sum())
    assert kg.run_template("race_count", {"circuit_id": 14}).rows[0]["Races_Held"] == real == 74
    lst = kg.run_template("race_list", {"circuit_id": 14})
    assert len(lst.rows) == 30 and all(r["Total_Races"] == real for r in lst.rows)


def test_empty_results_are_reported(kg):
    rr = kg.run_template("race_result", {"race_id": None, "grand_prix": "German Grand Prix", "race_year": 2020,
                                         "race_exists": False})
    assert rr.status == "empty" and "no 2020 German Grand Prix" in rr.message
    rr = kg.run_template("driver_summary", {"driver_id": 846, "circuit_id": 6, "year_to": 2015})   # Norris before his debut
    assert rr.status == "empty" and rr.message.startswith("The knowledge graph has no data")
    rr = kg.run_template("fastest_pit_stops", {"year_from": 2005, "year_to": 2005})
    assert rr.status == "empty" and "2011" in rr.message


def test_subgraph_is_returned_for_graphical_templates(kg):
    rr = kg.run_template("race_result", {"race_id": 1020})
    g = rr.graph
    assert g and g["nodes"] and g["edges"]
    assert "(Result)-[:BY_DRIVER]->(Driver)" in g["patterns"]
    assert any("Max Verstappen" in s for s in g["statements"])
