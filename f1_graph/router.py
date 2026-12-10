"""Choose the Cypher template for an intent (Section 2.b: one intent, several templates).

Member 1's NLU gives the intent and the entities.  Within an intent the template depends on
(1) which entities are present and (2) a few keywords in the question ("per season", "pole",
"most stops", ...).  The decision is deterministic and returned with a reason for the trace.
"""
from __future__ import annotations

import re

from .templates import T

rx = lambda p: re.compile(p, re.I)  # noqa: E731

PER_SEASON = rx(r"\b(per|each|every|by)\s+(season|year)\b|season[- ]by[- ]season|year[- ]by[- ]year|\bseasons?\s+breakdown")
RELIABLE = rx(r"reliab|dependab|finish(ed)? rate|classified|how often did .* finish|bulletproof")
FAILURES = rx(r"fail|engine (problem|issue)|mechanical|break ?down|broke down|dnf|retire")
RANKING = rx(r"\b(which|what|who)\s+(team|constructor|teams|constructors)\b|\bmost\b|\bbest\b|\btop\b|\brank|\bleading\b|\bhighest\b")
TEAMMATE = rx(r"team[- ]?mates?|same (team|car)|as teammates|at (the same )?team")
CAREER = rx(r"\b(wins?|victor|podiums?|points|poles?|titles?|championships?|career|more races|stats|statistics|numbers)\b")
H2H_WORDS = rx(r"\b(ahead|beat|beaten|head[- ]to[- ]head|h2h|against|finished (in )?front|outfinish|battle|versus|vs\.?)\b")
QUALI = rx(r"out-?qualif|qualif|grid battle|on saturday")
WINNERS = rx(r"\bwinners?\b|\bwho (has )?won\b|\bwon (the|at|in)\b")
MOST_WINS = rx(r"\bmost (wins|victories|successful)|won (the )?most|\bwins at\b.*\bmost\b")
RACE_LIST = rx(r"which (races|grands? prix)|what races|list (the |all )?(races|grands? prix)|races (were )?held|grands? prix (were )?held")
GAINS = rx(r"\bgain|climb|made up|positions? (gained|made)|places|overtak|recover|grid (vs|versus|to) finish|biggest (jump|gap)|moved up")
POLE_FRONT = rx(r"\bpole\b|front row|grid|lined up|started (on|from)|starting (order|position)|top (three|3|ten|10) (on the )?grid")
DRIVER_Q = rx(r"\bpoles?\b|q3|qualif|front rows?|average (grid|qualifying)|grid position")
LONGEST = rx(r"\b(longest|slowest|worst)\b")
STOP_COUNT = rx(r"how many (pit )?stops|number of (pit )?stops|most (pit )?stops|fewest (pit )?stops|stops (did|per)|stop count")
AVG_STOPS = rx(r"average (number of )?(pit )?stops|stops per driver|typical(ly)? .*stops|usually stop")
TEAM_PIT = rx(r"\b(which|what) (team|constructor)|teams? (had|with) the (quickest|fastest|best)|crew")
CHANGES = rx(r"chang(ed|e|ing) teams?|switch|moved (to|teams)|transfer|swapped teams|new teams?")
LINEUP = rx(r"join|line-?up|drivers? (for|of|at)|who drove for|drove for|raced for|signed")
OVERVIEW = rx(r"how many (races|rounds|grands? prix|drivers|teams|constructors)|calendar|rounds|first race|last race|season (start|end)")
DRIVER_LIST = rx(r"\blist\b|\ball (the )?drivers\b|who raced|which drivers (raced|competed|took part)|drivers (who )?(raced|competed)")
TOP_N = rx(r"\btop\s*(ten|10)\b|\bfull (result|classification)|\bresults\b|\bclassification\b|\bfinishing order\b")
TOP_3 = rx(r"podium|top (three|3)")
RACE_COUNT = rx(r"how many (races|grands? prix|gps|times|editions)|number of (races|grands? prix|editions)|how often (has|was|did|is)")
POLE_ONLY = rx(r"\bpole\b|front row|starting grid|lined up|qualif")


def _season_count(p: dict) -> int | None:
    a, b = p.get("year_from"), p.get("year_to")
    return (b - a + 1) if a is not None and b is not None else None


def select(intent: str, p: dict, question: str) -> tuple[str | None, str, dict]:
    """-> (template_id or None, reason, extra params)."""
    q = question or ""
    has = lambda k: p.get(k) is not None  # noqa: E731
    season = has("year_from") or has("year_to")
    single_year = has("year")

    if intent == "driver_performance":
        if has("race_id") or p.get("race_exists") is False:
            return "driver_race_result", "a specific race was named", {}
        if PER_SEASON.search(q):
            return "driver_by_season", "asks for a per-season breakdown", {}
        return "driver_summary", "driver totals (optional season / circuit / team filters)", {}

    if intent == "constructor_performance":
        if FAILURES.search(q) and not RELIABLE.search(q):
            return "constructor_failures", "asks about failures / retirements", {}
        if has("constructor_id"):
            if PER_SEASON.search(q):
                return "constructor_by_season", "per-season breakdown for one team", {}
            return "constructor_summary", "one team over the period", {}
        if RELIABLE.search(q):
            n = _season_count(p) or 1
            return "constructor_reliability_ranking", "reliability ranking (no team named)", {"min_entries": 100 if n >= 5 else 20}
        return "constructor_ranking", "team ranking for the period (no team named)", {}

    if intent == "head_to_head":
        if QUALI.search(q):
            return "h2h_qualifying", "qualifying comparison", {}
        if has("constructor_id") or TEAMMATE.search(q):
            return "h2h_teammates", "teammate comparison", {}
        if CAREER.search(q) and not H2H_WORDS.search(q.replace("vs", "")):
            return "h2h_career", "compares totals (wins / podiums / points)", {}
        return "h2h_shared_races", "who finished ahead in shared races", {}

    if intent == "race_circuit_facts":
        if p.get("race_exists") is False:
            return "race_result", "the named race is not in the graph", {}
        if has("race_id") and POLE_ONLY.search(q):
            limit = 2 if re.search(r"front row", q, re.I) else 3
            return "race_grid", "race question about pole / front row / grid -> grid template", {"limit": limit}
        if has("race_id"):
            limit = 10 if TOP_N.search(q) and not TOP_3.search(q) else 3
            return "race_result", "a specific race was named", {"limit": limit}
        if RACE_COUNT.search(q) and not WINNERS.search(q) and not MOST_WINS.search(q):
            return "race_count", "counts the races held at a circuit / under a Grand Prix name", {}
        if MOST_WINS.search(q):
            return "most_wins_at", "most wins at a circuit / Grand Prix", {}
        if WINNERS.search(q):
            return "winners_list", "winners of a Grand Prix / circuit", {}
        if RACE_LIST.search(q) or (has("grand_prix") and not has("circuit_id")):
            return "race_list", "races held at a circuit / under a name", {}
        if has("circuit_id"):
            return "circuit_info", "facts about a circuit", {}
        return None, "needs a race, a Grand Prix name or a circuit", {}

    if intent == "qualifying_grid":
        race_known = has("race_id") or (has("circuit_id") and single_year)
        if p.get("race_exists") is False:
            return "race_grid", "the named race is not in the graph", {"limit": 3}
        if race_known and GAINS.search(q):
            return "positions_gained", "places gained in one race", {}
        if race_known and not has("driver_id"):
            limit = 10 if TOP_N.search(q) else (2 if re.search(r"front row", q, re.I) else 3)
            return "race_grid", "grid of one race", {"limit": limit}
        if has("driver_id"):
            return "driver_qualifying", "one driver's qualifying record", {}
        if season:
            return "qualifying_ranking", "qualifying ranking for the period", {}
        if race_known:
            return "race_grid", "grid of one race", {"limit": 3}
        return None, "needs a race, a driver or a season", {}

    if intent == "pit_stops_strategy":
        one_race = has("race_id") or (has("circuit_id") and single_year)
        if one_race and has("driver_id") and not re.search(r"fastest|quickest|slowest|longest", q, re.I):
            return "driver_race_stops", "one driver's stops in one race", {}
        if TEAM_PIT.search(q) and not has("race_id") and not has("driver_id"):
            return "team_pit_ranking", "teams ranked by pit-stop time", {}
        if AVG_STOPS.search(q) and not has("race_id"):
            return "average_stops", "average stops over races", {}
        if one_race and STOP_COUNT.search(q):
            return "race_stop_counts", "stops per driver in one race", {}
        if LONGEST.search(q):
            return "slowest_pit_stops", "longest stops", {}
        if STOP_COUNT.search(q) and not has("race_id"):
            return "average_stops", "stop counts over several races", {}
        return "fastest_pit_stops", "fastest stops in the given scope", {}

    if intent == "season_history":
        a, b = p.get("year_from"), p.get("year_to")
        if CHANGES.search(q) and (a is not None or b is not None):
            if a is not None and b is not None and a != b:
                y1, y2 = a, b
            else:
                y2 = a if a is not None else b
                y1 = y2 - 1
            return "team_changes", f"primary-team changes {y1} -> {y2}", {"y1": y1, "y2": y2}
        if has("constructor_id") and single_year:
            return "team_lineup", "a team's drivers in one season", {}
        if OVERVIEW.search(q):
            return "season_overview", "size of the season", {}
        if DRIVER_LIST.search(q):
            return "season_drivers", "drivers of the season", {}
        return "season_points_table", "points leader / table for the season", {}

    if intent == "driver_profile":
        return "driver_profile", "driver biography and career span", {}

    return None, f"no template for intent {intent}", {}


def requirement_met(template_id: str, params: dict) -> tuple[bool, list[str]]:
    """Check `requires` ("a|b" = one of) against the final parameters."""
    missing = []
    for req in T[template_id].requires:
        if not any(params.get(k) is not None for k in req.split("|")):
            missing.append(req)
    return not missing, missing
