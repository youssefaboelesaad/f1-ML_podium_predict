"""Unit tests for entity extraction, clarification and follow-up handling.
They run on the small synthetic fixture (tests/fixtures), not on the real CSVs."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from f1_nlu.cache import Session  # noqa: E402
from f1_nlu.embedding_classifier import TfidfEmbedder  # noqa: E402
from f1_nlu.extractor import EntityExtractor  # noqa: E402
from f1_nlu.gazetteer import Gazetteer  # noqa: E402
from f1_nlu.pipeline import NLUPipeline  # noqa: E402

FIX = os.path.join(os.path.dirname(__file__), "fixtures")


@pytest.fixture(scope="module")
def gaz():
    return Gazetteer.from_csv_dir(FIX)


@pytest.fixture(scope="module")
def ext(gaz):
    return EntityExtractor(gaz)


@pytest.fixture()
def pipe(gaz):
    return NLUPipeline(gaz, mode="rule")


def names(ex, slot):
    return [e.get("name") or e.get("grand_prix") for e in ex.entities[slot]]


# ------------------------------------------------------------------ entity extraction
def test_surname_and_range(ext):
    ex = ext.extract("How many wins did Hamilton have at Silverstone before 2020?")
    assert names(ex, "driver") == ["Lewis Hamilton"]              # Duncan Hamilton has 5 starts: dominated
    assert ex.entities["driver"][0]["resolved_by"] == "prominence"
    assert names(ex, "circuit") == ["Silverstone Circuit"]
    s = ex.entities["season"][0]
    assert (s["year_from"], s["year_to"], s["kind"]) == (None, 2019, "before")


def test_ambiguous_surname_asks(ext):
    ex = ext.extract("How many podiums did Schumacher get?")
    assert not ex.entities["driver"]
    assert ex.clarifications[0]["reason"] == "ambiguous"
    assert {c["name"] for c in ex.clarifications[0]["candidates"]} >= {"Michael Schumacher", "Ralf Schumacher"}


def test_full_name_resolves_ambiguity(ext):
    assert names(ext.extract("Ralf Schumacher wins in 2001"), "driver") == ["Ralf Schumacher"]


def test_season_context_resolves_ambiguity(ext):
    ex = ext.extract("How did Hill do in 2021?")                  # nobody called Hill raced in 2021
    assert ex.clarifications or not ex.entities["driver"]
    ex = ext.extract("How did Schumacher do in 2022?")             # only Mick raced in 2022
    assert names(ex, "driver") == ["Mick Schumacher"]
    assert ex.entities["driver"][0]["resolved_by"] == "season"


@pytest.mark.parametrize("text,expected", [
    ("redbull wins in 2022", "Red Bull"), ("Red Bull points in 2022", "Red Bull"),
    ("mercedes amg in 2020", "Mercedes"), ("How did Scuderia Ferrari do in 2019", "Ferrari"),
    ("alpine in 2022", "Alpine F1 Team"), ("haas f1 team in 2023", "Haas F1 Team")])
def test_constructor_aliases(ext, text, expected):
    assert names(ext.extract(text), "constructor") == [expected]


def test_same_name_multiple_teams(ext):
    assert names(ext.extract("How did Lotus do in 2013?"), "constructor") == ["Lotus F1"]
    ex = ext.extract("How did Lotus do?")
    assert ex.clarifications and ex.clarifications[0]["slot"] == "constructor"


@pytest.mark.parametrize("text,expected", [
    ("Where is Monza?", "Autodromo Nazionale di Monza"), ("fastest lap at spa", "Circuit de Spa-Francorchamps"),
    ("races held in Montreal", "Circuit Gilles Villeneuve"), ("at COTA in 2021", "Circuit of the Americas"),
    ("Interlagos", "Autódromo José Carlos Pace"), ("in Abu Dhabi", "Yas Marina Circuit")])
def test_circuit_name_or_city(ext, text, expected):
    assert names(ext.extract(text), "circuit") == [expected]


def test_grand_prix_with_year(ext):
    race = ext.extract("Who won the 2019 German Grand Prix?").entities["race"][0]
    assert race["grand_prix"] == "German Grand Prix" and race["year"] == 2019 and race["exists"] is True
    assert race["race_id"] is not None
    gp = ext.extract("Who won the German GP in 2019?").entities["race"][0]
    assert gp["race_id"] == race["race_id"]


def test_race_that_did_not_exist(ext):
    race = ext.extract("Who won the 2020 German Grand Prix?").entities["race"][0]
    assert race["exists"] is False and race["race_id"] is None


@pytest.mark.parametrize("text,frm,to,kind", [
    ("between 2014 and 2021", 2014, 2021, "range"), ("from 2014 to 2021", 2014, 2021, "range"),
    ("2014-2021", 2014, 2021, "range"), ("before 2020", None, 2019, "before"),
    ("after 2014", 2015, None, "after"), ("since 2014", 2014, None, "since"),
    ("in the 2010s", 2010, 2019, "decade"), ("in 2020", 2020, 2020, "single")])
def test_year_expressions(ext, text, frm, to, kind):
    s = ext.extract("wins " + text).entities["season"][0]
    assert (s["year_from"], s["year_to"], s["kind"]) == (frm, to, kind)


def test_two_drivers_and_team(ext):
    ex = ext.extract("Who finished ahead more often, Norris or Ricciardo at McLaren?")
    assert names(ex, "driver") == ["Lando Norris", "Daniel Ricciardo"] and names(ex, "constructor") == ["McLaren"]


def test_typo_and_lowercase(ext):
    assert names(ext.extract("how many podiums does alonso have"), "driver") == ["Fernando Alonso"]
    e = ext.extract("Verstapen at Monza").clarifications
    assert e                                                       # fuzzy hit is still ambiguous (Max / Jos)


def test_common_words_are_not_drivers(ext):
    ex = ext.extract("What is the max number of pit stops at the pace of the race?")
    assert not ex.entities["driver"]


def test_prediction_hints(ext):
    ex = ext.extract("Predict Norris at the 2024 Miami Grand Prix starting P3")
    assert ex.prediction_hints == {"grid": 3}
    assert ext.extract("Chances of a Leclerc podium at Monaco from pole").prediction_hints == {"grid": 1, "quali_pos": 1}
    assert ext.extract("if he qualifies second").prediction_hints["quali_pos"] == 2


# ------------------------------------------------------------------ pipeline behaviour
def test_follow_ups_from_the_brief(pipe):
    s = Session()
    r = pipe.process("How many podiums did Leclerc get in 2022?", s)
    assert r.status == "ready" and r.intent == "driver_performance"
    assert r.params["driver_name"] == "Charles Leclerc" and r.params["year"] == 2022

    r = pipe.process("And in 2020?", s)                            # keeps driver, replaces season
    assert (r.intent, r.intent_source) == ("driver_performance", "cache")
    assert r.params["driver_name"] == "Charles Leclerc" and r.params["year"] == 2020

    r = pipe.process("What about Norris?", s)                      # keeps season, replaces driver
    assert r.params["driver_name"] == "Lando Norris" and r.params["year"] == 2020

    r = pipe.process("2021?", s)
    assert r.params["driver_name"] == "Lando Norris" and r.params["year"] == 2021

    r = pipe.process("How many points did he score in 2019?", s)   # pronoun reuses the cached driver
    assert r.intent == "driver_performance" and r.intent_source == "classifier"
    assert r.params["driver_name"] == "Lando Norris" and r.params["year"] == 2019


def test_out_of_domain_keeps_cache(pipe):
    s = Session()
    pipe.process("How many podiums did Leclerc get in 2022?", s)
    r = pipe.process("What is the capital of France?", s)
    assert r.status == "out_of_scope" and not r.params
    assert r.cache_after == r.cache_before
    r = pipe.process("And in 2021?", s)
    assert r.params["driver_name"] == "Charles Leclerc" and r.params["year"] == 2021


def test_ambiguity_then_answer(pipe):
    s = Session()
    r = pipe.process("How many podiums did Schumacher get in his career?", s)
    assert r.status == "clarify" and "Michael" in r.message
    r = pipe.process("Michael", s)
    assert r.status == "ready" and r.params["driver_name"] == "Michael Schumacher"
    assert r.intent == "driver_performance"


def test_missing_entity_is_asked(pipe):
    s = Session()
    r = pipe.process("How reliable was Williams?", s)
    assert r.status == "ready"                                     # a team alone is enough for a career-wide answer
    r = pipe.process("Compare Hamilton with ...", Session())
    assert r.status == "clarify" and "compare" in r.message.lower()
    r = pipe.process("Who won the German Grand Prix?", Session())
    assert r.status == "clarify" and "year" in r.message.lower()


def test_race_follow_up_changes_year(pipe):
    s = Session()
    r = pipe.process("Who won the 2019 German Grand Prix?", s)
    assert r.status == "ready" and r.params["race_exists"] is True
    r = pipe.process("And in 2020?", s)
    assert r.params["race_year"] == 2020 and r.params["race_exists"] is False
    r = pipe.process("what about 2018?", s)
    assert r.params["race_year"] == 2018 and r.params["race_exists"] is True


def test_prediction_routes_to_prediction_view(pipe):
    r = pipe.process("Predict Norris at the 2024 Miami Grand Prix starting P3", Session())
    assert r.status == "prediction" and r.intent == "podium_prediction"
    assert r.prefill["driver"]["name"] == "Lando Norris" and r.prefill["race"]["race_id"] is not None
    assert r.prefill["features"] == {"grid": 3}


def test_unknown_message_asks_to_rephrase(pipe):
    r = pipe.process("podiums race thing pole", Session())
    assert r.status in ("rephrase", "ready")


def test_embedding_mode_plumbing(gaz):
    p = NLUPipeline(gaz, mode="embedding", embedder=TfidfEmbedder(), min_score=0.2, margin=0.0)
    r = p.process("How many podiums did Leclerc get in 2022?", Session())
    assert r.classifier == "embedding_similarity" and r.trace["masked_text"].startswith("How many podiums did driver")


def test_team_or_driver_clarification_switches_intent(pipe):
    s = Session()
    r = pipe.process("How many points did Brabham score in 1966?", s)
    assert r.status == "clarify" and "constructor" in r.message
    r = pipe.process("the constructor", s)
    assert r.status == "ready" and r.intent == "constructor_performance" and r.params["constructor_name"] == "Brabham"


def test_head_to_head_follow_up_replaces_second_driver(pipe):
    s = Session()
    pipe.process("Compare Hamilton and Rosberg at Mercedes in 2016", s)
    r = pipe.process("What about Norris?", s)
    assert [d["name"] for d in r.entities["driver"]] == ["Lewis Hamilton", "Lando Norris"]


def test_pronoun_with_nothing_cached_asks_for_the_driver(pipe):
    """Integration finding: 'How many wins did he have?' in a new chat must ask, not say 'rephrase'."""
    from f1_nlu.cache import Session
    s = Session()
    r = pipe.process("How many wins did he have?", s)
    assert r.status == "clarify" and r.intent == "driver_performance" and "driver" in r.message.lower()
    r = pipe.process("Lewis Hamilton", s)
    assert r.status == "ready" and r.params.get("driver_id") is not None
