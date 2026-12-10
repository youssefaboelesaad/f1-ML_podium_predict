"""Library of parameterised Cypher templates (Milestone 3, Section 2.b).

Rules every template follows
* Written against the Milestone 2 schema exactly (labels, relationship types and directions,
  property names such as constructor_name / circuit_name / circuit_loc / circuit_country).
* User text never reaches the query string: every value is a $parameter.  The retriever always
  passes ALL parameters in PARAM_KEYS (None when unknown), so optional filters are written as
  `($x IS NULL OR ...)`.
* Every query ends with LIMIT or is a pure aggregation, so the context given to the LLM is small.
* Columns have readable names (AS ...): the LLM, the trace and the evaluation read them by name.
* Arithmetic avoids engine-specific helpers (round(x, 2) is written as round(x*100)/100.0) so the
  same text runs on Neo4j and on the FalkorDB engine used by the offline tests.

Hops (Section 2.a needs >= 3 types crossing two or more hops): most templates go
Result -> Race -> Season and/or Result -> Race -> Circuit; see `hops` on each template.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# Parameters every template may reference.  The retriever fills missing ones with None.
PARAM_KEYS = ("driver_id", "driver2_id", "constructor_id", "circuit_id", "race_id", "grand_prix", "race_year",
              "year_from", "year_to", "year", "y1", "y2", "limit", "min_entries", "mech_words", "excl_words",
              "non_start_statuses", "cutoff_date")

DRIVER = "d.forename + ' ' + d.surname"
SEASON_FILTER = "($year_from IS NULL OR s.year >= $year_from) AND ($year_to IS NULL OR s.year <= $year_to)"
NON_START = ["Did not qualify", "Did not prequalify", "Withdrew"]      # Milestone 2, query 4
CLASSIFIED = "(st.status = 'Finished' OR st.status STARTS WITH '+')"   # Milestone 2, query 2

# Milestone 1, Q3: status text -> car-component failure (same lists as f1_predict/features.py)
MECH_WORDS = ["engine", "gearbox", "transmission", "clutch", "hydraulic", "electric", "radiator", "suspension",
              "brake", "differential", "overheat", "mechanical", "power unit", "turbo", "fuel", "oil", "water",
              "throttle", "steering", "exhaust", "driveshaft", "halfshaft", "axle", "battery", "ers",
              "power loss", "vibration", "spark", "pneumatic", "cooling", "pump", "injection", "ignition",
              "alternator", "magneto", "crankshaft", "piston", "valve", "wheel bearing", "drivetrain",
              "technical", "distributor", "launch control"]
EXCL_WORDS = ["driver", "collision", "accident", "spun", "disqualified", "excluded", "damage", "debris",
              "puncture", "tyre", "wheel nut", "out of fuel", "fuel rig", "illness", "injur", "withdrew",
              "did not", "underweight", "safety", "physical", "fatal", "not classified", "retired", "handling"]


@dataclass(frozen=True)
class Template:
    id: str
    intent: str
    description: str                 # what question family it answers
    cypher: str
    scope: str                       # what the figures cover / exclude (goes into the LLM prompt)
    requires: tuple = ()             # params that must be non-null; each item may be "a|b" (one of)
    hops: str = ""                   # path the query walks, for the report
    graphical: bool = False          # rows are individual fact nodes -> show the subgraph
    subgraph: str = ""               # query returning the paths behind the rows (graphical only)
    empty_col: str | None = None     # aggregate row counts as "no data" when this column is 0/None
    defaults: dict = field(default_factory=dict)
    example: str = ""


T: dict[str, Template] = {}


def _add(t: Template):
    assert t.id not in T, t.id
    T[t.id] = t


# =====================================================================================================
# 1. DRIVER PERFORMANCE
# =====================================================================================================
_add(Template(
    "driver_summary", "driver_performance",
    "Totals for one driver, optionally restricted to seasons, a circuit and/or a constructor: "
    "races, wins, podiums, points, average and best finish.",
    f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
MATCH (ra)-[:AT_CIRCUIT]->(ci:Circuit)
MATCH (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE {SEASON_FILTER}
  AND ($circuit_id IS NULL OR ci.circuitId = $circuit_id) AND ($grand_prix IS NULL OR ra.name = $grand_prix)
  AND ($constructor_id IS NULL OR c.constructorId = $constructor_id)
RETURN {DRIVER} AS Driver,
       count(DISTINCT ra) AS Races,
       count(DISTINCT CASE WHEN res.position = 1 THEN ra END) AS Wins,
       count(DISTINCT CASE WHEN res.position <= 3 THEN ra END) AS Podiums,
       count(DISTINCT CASE WHEN res.grid = 1 THEN ra END) AS Starts_From_Pole,
       round(sum(res.points) * 100) / 100.0 AS Points,
       round(avg(res.positionOrder) * 100) / 100.0 AS Avg_Finish,
       min(res.positionOrder) AS Best_Finish,
       min(s.year) AS First_Season, max(s.year) AS Last_Season
""",
    "Grand Prix results only (sprints are not in the graph). A win is position 1, a podium position 1-3. "
    "Average finish uses positionOrder over every race entry, retirements included. Points are the "
    "points scored in those races as stored in the data.",
    requires=("driver_id",), hops="Driver<-Result->Race->Season, Race->Circuit, Result->Constructor",
    example="How many wins did Hamilton have at Silverstone before 2020?"))

_add(Template(
    "driver_by_season", "driver_performance",
    "One driver's season-by-season record (races, wins, podiums, points).",
    f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
MATCH (ra)-[:AT_CIRCUIT]->(ci:Circuit)
WHERE {SEASON_FILTER} AND ($circuit_id IS NULL OR ci.circuitId = $circuit_id) AND ($grand_prix IS NULL OR ra.name = $grand_prix)
WITH d, s, count(DISTINCT ra) AS races,
     count(DISTINCT CASE WHEN res.position = 1 THEN ra END) AS wins,
     count(DISTINCT CASE WHEN res.position <= 3 THEN ra END) AS podiums,
     sum(res.points) AS points
RETURN {DRIVER} AS Driver, s.year AS Season, races AS Races, wins AS Wins, podiums AS Podiums,
       round(points * 100) / 100.0 AS Points
ORDER BY Season
LIMIT 40
""",
    "Grand Prix results only, one row per season the driver entered (at most 40 rows).",
    requires=("driver_id",), hops="Driver<-Result->Race->Season",
    example="Show Lewis Hamilton's wins per season"))

_add(Template(
    "driver_race_result", "driver_performance",
    "How one driver did in one specific race: team, grid, finish, points and status.",
    f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(ra:Race {{raceId: $race_id}})
MATCH (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
MATCH (res)-[:HAS_STATUS]->(st:Status)
MATCH (ra)-[:AT_CIRCUIT]->(ci:Circuit)
RETURN {DRIVER} AS Driver, ra.name AS Race, ra.year AS Season, ci.circuit_name AS Circuit,
       c.constructor_name AS Constructor, res.grid AS Grid, res.positionText AS Finish,
       res.positionOrder AS Position_Order, res.points AS Points, st.status AS Status, res.laps AS Laps
ORDER BY Position_Order
LIMIT 5
""",
    "One race. Finish is the official classification text (R = retired, D = disqualified, ...). Grid 0 means a pit-lane start.",
    requires=("driver_id", "race_id"), hops="Driver<-Result->Race->Circuit, Result->Status, Result->Constructor",
    graphical=True,
    subgraph="""
MATCH p1 = (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(ra:Race {raceId: $race_id})
MATCH p2 = (res)-[:FOR_CONSTRUCTOR]->(:Constructor)
MATCH p3 = (res)-[:HAS_STATUS]->(:Status)
MATCH p4 = (ra)-[:AT_CIRCUIT]->(:Circuit)
RETURN p1, p2, p3, p4
LIMIT 5
""",
    example="Where did Leclerc finish in the 2022 Monaco Grand Prix?"))

# =====================================================================================================
# 2. CONSTRUCTOR PERFORMANCE
# =====================================================================================================
_add(Template(
    "constructor_summary", "constructor_performance",
    "One constructor over a period: entries, wins, podiums, points and reliability (classified finishes / entries).",
    f"""
MATCH (c:Constructor {{constructorId: $constructor_id}})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
MATCH (res)-[:HAS_STATUS]->(st:Status)
WHERE {SEASON_FILTER}
WITH c, s, ra, res, CASE WHEN {CLASSIFIED} THEN 1 ELSE 0 END AS classified
RETURN c.constructor_name AS Constructor, min(s.year) AS From_Season, max(s.year) AS To_Season,
       count(DISTINCT ra) AS Races, count(res) AS Entries, sum(classified) AS Classified,
       round(1000.0 * sum(classified) / count(res)) / 1000.0 AS Reliability,
       count(DISTINCT CASE WHEN res.position = 1 THEN ra END) AS Wins,
       sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS Podium_Finishes,
       round(sum(res.points) * 100) / 100.0 AS Points
""",
    "Grand Prix results only. Reliability = share of the team's race entries with a classified finish "
    "(status 'Finished' or '+N Laps'), as in Milestone 2, from 0 to 1. Points are summed race points, "
    "not the official constructors' standings.",
    requires=("constructor_id",), hops="Constructor<-Result->Race->Season, Result->Status",
    example="How reliable was Williams between 2014 and 2021?"))

_add(Template(
    "constructor_by_season", "constructor_performance",
    "One constructor season by season: entries, wins, points, reliability.",
    f"""
MATCH (c:Constructor {{constructorId: $constructor_id}})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
MATCH (res)-[:HAS_STATUS]->(st:Status)
WHERE {SEASON_FILTER}
WITH c, s, count(res) AS entries, sum(CASE WHEN {CLASSIFIED} THEN 1 ELSE 0 END) AS classified,
     count(DISTINCT CASE WHEN res.position = 1 THEN ra END) AS wins, sum(res.points) AS points
RETURN c.constructor_name AS Constructor, s.year AS Season, entries AS Entries, wins AS Wins,
       round(points * 100) / 100.0 AS Points, round(1000.0 * classified / entries) / 1000.0 AS Reliability
ORDER BY Season
LIMIT 40
""",
    "Grand Prix results only, one row per season (at most 40).",
    requires=("constructor_id",), hops="Constructor<-Result->Race->Season, Result->Status",
    example="How many wins did McLaren get each season in the 2010s?"))

_add(Template(
    "constructor_ranking", "constructor_performance",
    "Constructors ranked by points (then wins) over a season or range of seasons.",
    f"""
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE {SEASON_FILTER}
WITH c, count(res) AS entries, count(DISTINCT CASE WHEN res.position = 1 THEN ra END) AS wins,
     sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS podiums, sum(res.points) AS points
RETURN c.constructor_name AS Constructor, entries AS Entries, wins AS Wins, podiums AS Podium_Finishes,
       round(points * 100) / 100.0 AS Points
ORDER BY Points DESC, Wins DESC
LIMIT 10
""",
    "Grand Prix points summed per constructor (sprints excluded, so this can differ from the official "
    "constructors' championship). Top 10 only.",
    requires=("year_from|year_to",), hops="Constructor<-Result->Race->Season",
    example="Which constructor scored the most points in 2020?"))

_add(Template(
    "constructor_reliability_ranking", "constructor_performance",
    "Constructors ranked by reliability over a period (with a minimum number of entries).",
    f"""
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
MATCH (res)-[:HAS_STATUS]->(st:Status)
WHERE {SEASON_FILTER}
WITH c, count(res) AS entries, sum(CASE WHEN {CLASSIFIED} THEN 1 ELSE 0 END) AS classified
WHERE entries >= $min_entries
RETURN c.constructor_name AS Constructor, entries AS Entries, classified AS Classified,
       round(1000.0 * classified / entries) / 1000.0 AS Reliability
ORDER BY Reliability DESC, Entries DESC
LIMIT 10
""",
    "Reliability = classified finishes / race entries (Milestone 2 definition). Only constructors with at "
    "least min_entries entries in the period are ranked. Top 10 only.",
    requires=("year_from|year_to",), hops="Constructor<-Result->Race->Season, Result->Status",
    example="Which team was the most reliable between 2014 and 2021?"))

_add(Template(
    "constructor_failures", "constructor_performance",
    "Car-failure retirements per constructor (status text matched with the Milestone 1 mechanical list).",
    f"""
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
MATCH (res)-[:HAS_STATUS]->(st:Status)
WHERE {SEASON_FILTER} AND ($constructor_id IS NULL OR c.constructorId = $constructor_id)
WITH c, res, toLower(st.status) AS status
WITH c, res, status,
     CASE WHEN any(w IN $mech_words WHERE status CONTAINS w) AND NOT any(w IN $excl_words WHERE status CONTAINS w)
          THEN 1 ELSE 0 END AS failure
WITH c, count(res) AS entries, sum(failure) AS failures
WHERE failures > 0
RETURN c.constructor_name AS Constructor, entries AS Entries, failures AS Car_Failures,
       round(1000.0 * failures / entries) / 1000.0 AS Failure_Rate
ORDER BY Car_Failures DESC, Failure_Rate DESC
LIMIT 10
""",
    "A car failure is a retirement whose status names a component (engine, gearbox, hydraulics, ...) and "
    "not a crash, a driver issue or a vague 'Retired' (Milestone 1, Q3 keyword mapping). Grand Prix results only.",
    requires=("year_from|year_to|constructor_id",), hops="Constructor<-Result->Race->Season, Result->Status",
    defaults={"mech_words": MECH_WORDS, "excl_words": EXCL_WORDS},
    example="Which team had the most engine failures in 2018?"))

# =====================================================================================================
# 3. HEAD TO HEAD
# =====================================================================================================
_H2H_BASE = f"""
MATCH (d1:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(r1:Result)-[:FOR_RACE]->(ra:Race)<-[:FOR_RACE]-(r2:Result)-[:BY_DRIVER]->(d2:Driver {{driverId: $driver2_id}})
MATCH (ra)-[:IN_SEASON]->(s:Season)
MATCH (r1)-[:FOR_CONSTRUCTOR]->(c1:Constructor)
MATCH (r2)-[:FOR_CONSTRUCTOR]->(c2:Constructor)
WHERE {SEASON_FILTER}"""

_add(Template(
    "h2h_teammates", "head_to_head",
    "Two drivers as teammates: races they shared in the same car make, and who finished ahead (positionOrder).",
    _H2H_BASE + """
  AND c1 = c2 AND ($constructor_id IS NULL OR c1.constructorId = $constructor_id)
WITH d1, d2, c1, ra, s, min(r1.positionOrder) AS p1, min(r2.positionOrder) AS p2
RETURN d1.forename + ' ' + d1.surname AS Driver_1, d2.forename + ' ' + d2.surname AS Driver_2,
       c1.constructor_name AS Constructor, min(s.year) AS From_Season, max(s.year) AS To_Season,
       count(ra) AS Shared_Races,
       sum(CASE WHEN p1 < p2 THEN 1 ELSE 0 END) AS Driver_1_Ahead,
       sum(CASE WHEN p2 < p1 THEN 1 ELSE 0 END) AS Driver_2_Ahead
ORDER BY Shared_Races DESC
LIMIT 10
""",
    "Only races where both drove for the same constructor. 'Ahead' compares positionOrder, so a retirement "
    "counts as finishing behind. A shared drive (1950s) uses the driver's best car in that race.",
    requires=("driver_id", "driver2_id"), hops="Driver<-Result->Race<-Result->Driver, Result->Constructor, Race->Season",
    example="Who finished ahead more often, Norris or Ricciardo at McLaren?"))

_add(Template(
    "h2h_shared_races", "head_to_head",
    "Two drivers in every race they both entered (any teams): who finished ahead, and how many of those races were as teammates.",
    _H2H_BASE + """
WITH d1, d2, ra, min(r1.positionOrder) AS p1, min(r2.positionOrder) AS p2,
     max(CASE WHEN c1 = c2 THEN 1 ELSE 0 END) AS same_team
RETURN d1.forename + ' ' + d1.surname AS Driver_1, d2.forename + ' ' + d2.surname AS Driver_2,
       count(ra) AS Shared_Races, sum(same_team) AS As_Teammates,
       sum(CASE WHEN p1 < p2 THEN 1 ELSE 0 END) AS Driver_1_Ahead,
       sum(CASE WHEN p2 < p1 THEN 1 ELSE 0 END) AS Driver_2_Ahead
""",
    "Every race both drivers entered, whatever their teams. 'Ahead' compares positionOrder (retirements count as behind).",
    requires=("driver_id", "driver2_id"), hops="Driver<-Result->Race<-Result->Driver, Race->Season",
    empty_col="Shared_Races",
    example="Head to head record Ayrton Senna vs Alain Prost"))

_add(Template(
    "h2h_career", "head_to_head",
    "Side-by-side career (or period) totals of two drivers: races, wins, podiums, pole starts, points.",
    f"""
MATCH (d:Driver)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE d.driverId IN [$driver_id, $driver2_id] AND {SEASON_FILTER}
RETURN {DRIVER} AS Driver, count(DISTINCT ra) AS Races,
       count(DISTINCT CASE WHEN res.position = 1 THEN ra END) AS Wins,
       count(DISTINCT CASE WHEN res.position <= 3 THEN ra END) AS Podiums,
       count(DISTINCT CASE WHEN res.grid = 1 THEN ra END) AS Starts_From_Pole,
       round(sum(res.points) * 100) / 100.0 AS Points
ORDER BY Wins DESC
LIMIT 2
""",
    "Grand Prix results only; each driver's own totals over the whole period, not only shared races. Points "
    "systems changed over the years, so points from different eras are not directly comparable.",
    requires=("driver_id", "driver2_id"), hops="Driver<-Result->Race->Season",
    example="Lewis Hamilton vs Max Verstappen: who has more wins?"))

_add(Template(
    "h2h_qualifying", "head_to_head",
    "Qualifying head-to-head: sessions both drivers took part in, and who qualified ahead.",
    f"""
MATCH (d1:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(q1:Qualifying)-[:FOR_RACE]->(ra:Race)<-[:FOR_RACE]-(q2:Qualifying)-[:BY_DRIVER]->(d2:Driver {{driverId: $driver2_id}})
MATCH (ra)-[:IN_SEASON]->(s:Season)
MATCH (q1)-[:FOR_CONSTRUCTOR]->(c1:Constructor)
MATCH (q2)-[:FOR_CONSTRUCTOR]->(c2:Constructor)
WHERE {SEASON_FILTER} AND ($constructor_id IS NULL OR (c1.constructorId = $constructor_id AND c2.constructorId = $constructor_id))
RETURN d1.forename + ' ' + d1.surname AS Driver_1, d2.forename + ' ' + d2.surname AS Driver_2,
       count(ra) AS Shared_Sessions,
       sum(CASE WHEN c1 = c2 THEN 1 ELSE 0 END) AS As_Teammates,
       sum(CASE WHEN q1.position < q2.position THEN 1 ELSE 0 END) AS Driver_1_Ahead,
       sum(CASE WHEN q2.position < q1.position THEN 1 ELSE 0 END) AS Driver_2_Ahead
""",
    "Qualifying records exist only from 1994 (complete from 2003). Compares qualifying position, not the grid.",
    requires=("driver_id", "driver2_id"), hops="Driver<-Qualifying->Race<-Qualifying->Driver, Race->Season",
    empty_col="Shared_Sessions",
    example="Who outqualified whom more often, Leclerc or Sainz in 2022?"))

# =====================================================================================================
# 4. RACE AND CIRCUIT FACTS
# =====================================================================================================
_add(Template(
    "race_result", "race_circuit_facts",
    "Result of one Grand Prix: winner / podium (or top N) with constructors, grid, plus race date and circuit.",
    """
MATCH (res:Result)-[:FOR_RACE]->(ra:Race {raceId: $race_id})-[:AT_CIRCUIT]->(ci:Circuit)
MATCH (res)-[:BY_DRIVER]->(d:Driver)
MATCH (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
MATCH (res)-[:HAS_STATUS]->(st:Status)
RETURN ra.name AS Race, ra.year AS Season, ra.round AS Round, toString(ra.date) AS Date,
       ci.circuit_name AS Circuit, ci.circuit_loc AS Location, ci.circuit_country AS Country,
       res.positionOrder AS Position, d.forename + ' ' + d.surname AS Driver, c.constructor_name AS Constructor,
       res.grid AS Grid, coalesce(res.time, st.status) AS Time_Or_Status
ORDER BY Position
LIMIT $limit
""",
    "One race, classification order (positionOrder). Time is the winner's race time or the gap to the winner.",
    requires=("race_id",), hops="Result->Race->Circuit, Result->Driver, Result->Constructor, Result->Status",
    graphical=True, defaults={"limit": 3},
    subgraph="""
MATCH p1 = (res:Result)-[:FOR_RACE]->(ra:Race {raceId: $race_id})-[:AT_CIRCUIT]->(:Circuit)
WHERE res.positionOrder <= $limit
MATCH p2 = (res)-[:BY_DRIVER]->(:Driver)
MATCH p3 = (res)-[:FOR_CONSTRUCTOR]->(:Constructor)
MATCH p4 = (ra)-[:IN_SEASON]->(:Season)
RETURN p1, p2, p3, p4
LIMIT 25
""",
    example="Who won the 2019 German Grand Prix?"))

_add(Template(
    "circuit_info", "race_circuit_facts",
    "Facts about a circuit: location, country, coordinates, how many Grands Prix were held there and when.",
    """
MATCH (ci:Circuit {circuitId: $circuit_id})
OPTIONAL MATCH (ra:Race)-[:AT_CIRCUIT]->(ci)
OPTIONAL MATCH (ra)-[:IN_SEASON]->(s:Season)
RETURN ci.circuit_name AS Circuit, ci.circuit_loc AS Location, ci.circuit_country AS Country,
       ci.lat AS Latitude, ci.lng AS Longitude,
       count(DISTINCT ra) AS Races_Held, min(s.year) AS First_Season, max(s.year) AS Last_Season,
       collect(DISTINCT ra.name)[0..5] AS Grand_Prix_Names
""",
    "Races_Held counts the championship Grands Prix in the data (1950-2024) held at this circuit.",
    requires=("circuit_id",), hops="Race->Circuit, Race->Season",
    example="Where is the Suzuka circuit located?"))

_add(Template(
    "race_list", "race_circuit_facts",
    "The Grands Prix held at a circuit (or under a Grand Prix name), most recent first, with the full total.",
    f"""
MATCH (ra:Race)-[:AT_CIRCUIT]->(ci:Circuit)
MATCH (ra)-[:IN_SEASON]->(s:Season)
WHERE ($circuit_id IS NULL OR ci.circuitId = $circuit_id) AND ($grand_prix IS NULL OR ra.name = $grand_prix)
  AND {SEASON_FILTER}
WITH ra, ci, s ORDER BY s.year DESC
WITH collect({{season: s.year, race: ra.name, date: toString(ra.date), circuit: ci.circuit_name}}) AS races
UNWIND races[0..30] AS x
RETURN x.season AS Season, x.race AS Race, x.date AS Date, x.circuit AS Circuit, size(races) AS Total_Races
ORDER BY Season DESC
LIMIT 30
""",
    "Championship Grands Prix in the data (1950-2024). At most 30 rows are listed (most recent first); "
    "Total_Races is the full count, not the number of rows shown.",
    requires=("circuit_id|grand_prix",), hops="Race->Circuit, Race->Season",
    example="Which races were held at Silverstone?"))

_add(Template(
    "race_count", "race_circuit_facts",
    "How many Grands Prix were held at a circuit or under a Grand Prix name (optionally within seasons).",
    f"""
MATCH (ra:Race)-[:AT_CIRCUIT]->(ci:Circuit)
MATCH (ra)-[:IN_SEASON]->(s:Season)
WHERE ($circuit_id IS NULL OR ci.circuitId = $circuit_id) AND ($grand_prix IS NULL OR ra.name = $grand_prix)
  AND {SEASON_FILTER}
RETURN count(DISTINCT ra) AS Races_Held, min(s.year) AS First_Season, max(s.year) AS Last_Season,
       collect(DISTINCT ci.circuit_name)[0..5] AS Circuits, collect(DISTINCT ra.name)[0..5] AS Grand_Prix_Names
""",
    "Counts championship Grands Prix in the data (1950-2024) matching the circuit / Grand Prix name and seasons.",
    requires=("circuit_id|grand_prix",), hops="Race->Circuit, Race->Season",
    empty_col="Races_Held",
    example="How many races were held at Monza?"))

_add(Template(
    "winners_list", "race_circuit_facts",
    "Winners of a Grand Prix name or of every race at a circuit, most recent first.",
    f"""
MATCH (res:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit)
MATCH (ra)-[:IN_SEASON]->(s:Season)
WHERE res.position = 1
  AND ($circuit_id IS NULL OR ci.circuitId = $circuit_id) AND ($grand_prix IS NULL OR ra.name = $grand_prix)
  AND {SEASON_FILTER}
MATCH (res)-[:BY_DRIVER]->(d:Driver)
MATCH (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
RETURN s.year AS Season, ra.name AS Race, ci.circuit_name AS Circuit, {DRIVER} AS Winner, c.constructor_name AS Constructor
ORDER BY Season DESC
LIMIT 25
""",
    "Race winners (position 1), at most 25 rows, most recent first.",
    requires=("circuit_id|grand_prix",), hops="Result->Race->Circuit, Race->Season, Result->Driver",
    example="Who won at the Hungaroring?"))

_add(Template(
    "most_wins_at", "race_circuit_facts",
    "Drivers with the most wins at a circuit or in a Grand Prix.",
    f"""
MATCH (res:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit)
MATCH (ra)-[:IN_SEASON]->(s:Season)
WHERE res.position = 1
  AND ($circuit_id IS NULL OR ci.circuitId = $circuit_id) AND ($grand_prix IS NULL OR ra.name = $grand_prix)
  AND {SEASON_FILTER}
MATCH (res)-[:BY_DRIVER]->(d:Driver)
WITH d, count(DISTINCT ra) AS wins, collect(s.year) AS years
RETURN {DRIVER} AS Driver, wins AS Wins, years AS Winning_Seasons
ORDER BY Wins DESC
LIMIT 10
""",
    "Race wins (position 1) only; top 10 drivers.",
    requires=("circuit_id|grand_prix",), hops="Result->Race->Circuit, Race->Season, Result->Driver",
    example="Who won the most races at Monaco?"))

# =====================================================================================================
# 5. QUALIFYING AND GRID
# =====================================================================================================
_RACE_PICK = ("($race_id IS NOT NULL AND ra.raceId = $race_id) OR "
              "($race_id IS NULL AND ci.circuitId = $circuit_id AND ra.year = $year)")

_add(Template(
    "race_grid", "qualifying_grid",
    "Front of the grid in one race (pole, front row, top N) with qualifying position and Q1-Q3 times.",
    f"""
MATCH (res:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit)
WHERE ({_RACE_PICK}) AND res.grid > 0
MATCH (res)-[:BY_DRIVER]->(d:Driver)
MATCH (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
OPTIONAL MATCH (q:Qualifying)-[:FOR_RACE]->(ra), (q)-[:BY_DRIVER]->(d)
RETURN ra.name AS Race, ra.year AS Season, res.grid AS Grid, {DRIVER} AS Driver, c.constructor_name AS Constructor,
       q.position AS Qualifying_Position, q.q1 AS Q1, q.q2 AS Q2, q.q3 AS Q3, res.positionOrder AS Finish
ORDER BY Grid
LIMIT $limit
""",
    "Grid = starting position from the race result (penalties included); qualifying records exist from 1994. "
    "Pole position = grid slot 1 here.",
    requires=("race_id|circuit_id",), hops="Result->Race->Circuit, Qualifying->Race, Result->Driver",
    graphical=True, defaults={"limit": 3},
    subgraph=f"""
MATCH p1 = (res:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit)
WHERE ({_RACE_PICK}) AND res.grid > 0 AND res.grid <= $limit
MATCH p2 = (res)-[:BY_DRIVER]->(d:Driver)
OPTIONAL MATCH p3 = (d)<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(ra)
RETURN p1, p2, p3
LIMIT 25
""",
    example="Who took pole at the 2022 Spanish Grand Prix?"))

_add(Template(
    "positions_gained", "qualifying_grid",
    "Drivers who gained the most places from grid to finish in one race.",
    f"""
MATCH (res:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit)
WHERE ({_RACE_PICK}) AND res.grid > 0 AND res.position IS NOT NULL
MATCH (res)-[:BY_DRIVER]->(d:Driver)
MATCH (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
RETURN ra.name AS Race, ra.year AS Season, {DRIVER} AS Driver, c.constructor_name AS Constructor,
       res.grid AS Grid, res.position AS Finish, res.grid - res.position AS Places_Gained
ORDER BY Places_Gained DESC, Finish ASC
LIMIT 5
""",
    "Classified finishers only (retired drivers have no finishing position); pit-lane starters (grid 0) excluded. Top 5.",
    requires=("race_id|circuit_id",), hops="Result->Race->Circuit, Result->Driver, Result->Constructor",
    graphical=True,
    subgraph=f"""
MATCH p1 = (res:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit)
WHERE ({_RACE_PICK}) AND res.grid > 0 AND res.position IS NOT NULL
MATCH p2 = (res)-[:BY_DRIVER]->(:Driver)
WITH p1, p2, res ORDER BY res.grid - res.position DESC LIMIT 5
RETURN p1, p2
""",
    example="Which driver gained the most places from the grid at Monza in 2021?"))

_add(Template(
    "driver_qualifying", "qualifying_grid",
    "One driver's qualifying record: qualifying P1s, front rows, Q3 appearances, average qualifying and grid position, starts from pole.",
    f"""
MATCH (d:Driver {{driverId: $driver_id}})
OPTIONAL MATCH (d)<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season), (ra)-[:AT_CIRCUIT]->(ci:Circuit)
WITH d, CASE WHEN q IS NOT NULL AND {SEASON_FILTER} AND ($circuit_id IS NULL OR ci.circuitId = $circuit_id) THEN q END AS q
WITH d, count(q) AS sessions, sum(CASE WHEN q.position = 1 THEN 1 ELSE 0 END) AS p1,
     sum(CASE WHEN q.position <= 2 THEN 1 ELSE 0 END) AS front_rows,
     sum(CASE WHEN q.q3 IS NOT NULL THEN 1 ELSE 0 END) AS q3, avg(q.position) AS avg_q
OPTIONAL MATCH (d)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(ra2:Race)-[:IN_SEASON]->(s:Season), (ra2)-[:AT_CIRCUIT]->(ci:Circuit)
WITH d, sessions, p1, front_rows, q3, avg_q,
     CASE WHEN res IS NOT NULL AND res.grid > 0 AND {SEASON_FILTER} AND ($circuit_id IS NULL OR ci.circuitId = $circuit_id) THEN res END AS res
RETURN d.forename + ' ' + d.surname AS Driver, count(res) AS Race_Starts,
       sum(CASE WHEN res.grid = 1 THEN 1 ELSE 0 END) AS Starts_From_Pole,
       round(avg(res.grid) * 100) / 100.0 AS Avg_Grid,
       sessions AS Qualifying_Sessions, p1 AS Qualifying_P1, front_rows AS Qualifying_Top2,
       q3 AS Q3_Appearances, round(avg_q * 100) / 100.0 AS Avg_Qualifying_Position
""",
    "Starts_From_Pole = grid slot 1 in race results (all years); this is the usual pole count. Qualifying_P1 = "
    "fastest in qualifying, from qualifying records (1994 onwards, complete from 2003); it can differ from "
    "pole on 2021-2022 sprint weekends and after grid penalties. Q3 exists only since 2006.",
    requires=("driver_id",), hops="Driver<-Qualifying->Race->Season, Driver<-Result->Race->Circuit",
    empty_col="Race_Starts",
    example="How many pole positions does Hamilton have?"))

_add(Template(
    "qualifying_ranking", "qualifying_grid",
    "Drivers ranked by pole positions / top-three qualifyings in a season or period.",
    f"""
MATCH (d:Driver)<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
MATCH (q)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE {SEASON_FILTER} AND ($constructor_id IS NULL OR c.constructorId = $constructor_id)
WITH d, count(q) AS sessions, sum(CASE WHEN q.position = 1 THEN 1 ELSE 0 END) AS p1,
     sum(CASE WHEN q.position <= 3 THEN 1 ELSE 0 END) AS top3, sum(CASE WHEN q.q3 IS NOT NULL THEN 1 ELSE 0 END) AS q3
RETURN {DRIVER} AS Driver, sessions AS Sessions, p1 AS Qualifying_P1, top3 AS Top3_Qualifyings, q3 AS Q3_Appearances
ORDER BY Qualifying_P1 DESC, Top3_Qualifyings DESC
LIMIT 10
""",
    "Qualifying records (1994 onwards). Qualifying_P1 = fastest in qualifying (can differ from the official pole on 2021-2022 sprint weekends). Top 10 drivers by qualifying P1, then top-three qualifyings.",
    requires=("year_from|year_to",), hops="Driver<-Qualifying->Race->Season",
    example="Which drivers qualified in the top three most often in 2019?"))

# =====================================================================================================
# 6. PIT STOPS AND STRATEGY
# =====================================================================================================
_PIT_FILTER = (f"{SEASON_FILTER} AND ($race_id IS NULL OR ra.raceId = $race_id) "
               "AND ($circuit_id IS NULL OR ci.circuitId = $circuit_id) AND ($driver_id IS NULL OR d.driverId = $driver_id) "
               "AND ($grand_prix IS NULL OR ra.name = $grand_prix)")
_PIT_TEAM = """
OPTIONAL MATCH (res:Result)-[:FOR_RACE]->(ra), (res)-[:BY_DRIVER]->(d), (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)"""

for _id, _order, _desc, _ex in (("fastest_pit_stops", "ASC", "Fastest", "What was the fastest pit stop at the 2023 Qatar Grand Prix?"),
                                ("slowest_pit_stops", "DESC", "Longest", "What was the longest pit stop in 2020?")):
    _add(Template(
        _id, "pit_stops_strategy",
        f"{_desc} pit stops in a race, season, circuit or for a driver.",
        f"""
MATCH (p:PitStop)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
MATCH (ra)-[:AT_CIRCUIT]->(ci:Circuit)
MATCH (p)-[:BY_DRIVER]->(d:Driver)
WHERE {_PIT_FILTER} AND p.milliseconds IS NOT NULL{_PIT_TEAM}
RETURN ra.name AS Race, s.year AS Season, {DRIVER} AS Driver, c.constructor_name AS Constructor,
       p.stop AS Stop, p.lap AS Lap, p.duration AS Duration, p.milliseconds / 1000.0 AS Seconds
ORDER BY Seconds {_order}
LIMIT 5
""",
        "Pit-stop data exists from 2011. Duration is the time in the pit lane (entry to exit), not only the "
        "stationary time, so it is ~20 s rather than 2-3 s. Red-flag stops can appear as very long durations.",
        requires=("race_id|year_from|year_to|circuit_id|driver_id|grand_prix",),
        hops="PitStop->Race->Season, Race->Circuit, PitStop->Driver, Result->Constructor",
        graphical=True,
        subgraph=f"""
MATCH p1 = (p:PitStop)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit)
MATCH (ra)-[:IN_SEASON]->(s:Season)
MATCH p2 = (p)-[:BY_DRIVER]->(d:Driver)
WHERE {_PIT_FILTER} AND p.milliseconds IS NOT NULL
WITH p1, p2, p ORDER BY p.milliseconds {_order} LIMIT 5
RETURN p1, p2
""",
        example=_ex))

_add(Template(
    "driver_race_stops", "pit_stops_strategy",
    "Every pit stop one driver made in one race (stop number, lap, duration).",
    """
MATCH (p:PitStop)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit)
WHERE ($race_id IS NOT NULL AND ra.raceId = $race_id) OR ($race_id IS NULL AND ci.circuitId = $circuit_id AND ra.year = $year)
MATCH (p)-[:BY_DRIVER]->(d:Driver {driverId: $driver_id})
RETURN d.forename + ' ' + d.surname AS Driver, ra.name AS Race, ra.year AS Season,
       p.stop AS Stop, p.lap AS Lap, p.duration AS Duration, p.milliseconds / 1000.0 AS Seconds
ORDER BY Stop
LIMIT 10
""",
    "Pit-stop data exists from 2011. The number of rows is the number of stops. Duration is pit-lane time.",
    requires=("driver_id", "race_id|circuit_id"), hops="PitStop->Race->Circuit, PitStop->Driver",
    graphical=True,
    subgraph="""
MATCH p1 = (p:PitStop)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit)
WHERE ($race_id IS NOT NULL AND ra.raceId = $race_id) OR ($race_id IS NULL AND ci.circuitId = $circuit_id AND ra.year = $year)
MATCH p2 = (p)-[:BY_DRIVER]->(d:Driver {driverId: $driver_id})
RETURN p1, p2
LIMIT 10
""",
    example="How many pit stops did Verstappen make in the 2021 Abu Dhabi Grand Prix?"))

_add(Template(
    "race_stop_counts", "pit_stops_strategy",
    "Number of stops per driver in one race, with the race average.",
    """
MATCH (p:PitStop)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit)
WHERE ($race_id IS NOT NULL AND ra.raceId = $race_id) OR ($race_id IS NULL AND ci.circuitId = $circuit_id AND ra.year = $year)
MATCH (p)-[:BY_DRIVER]->(d:Driver)
WITH ra, d, count(p) AS stops
WITH ra, collect({driver: d.forename + ' ' + d.surname, stops: stops}) AS per_driver, avg(stops) AS avg_stops
UNWIND per_driver AS x
RETURN ra.name AS Race, ra.year AS Season, x.driver AS Driver, x.stops AS Stops,
       round(avg_stops * 100) / 100.0 AS Race_Avg_Stops_Per_Driver
ORDER BY Stops DESC, Driver
LIMIT 20
""",
    "Pit-stop data exists from 2011. Drivers who never stopped have no pit-stop record, so the average is over drivers who stopped.",
    requires=("race_id|circuit_id",), hops="PitStop->Race->Circuit, PitStop->Driver",
    example="Who made the most pit stops at Spa in 2022?"))

_add(Template(
    "average_stops", "pit_stops_strategy",
    "Average number of stops per driver per race at a circuit, in a season, for a driver or a team.",
    f"""
MATCH (p:PitStop)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
MATCH (ra)-[:AT_CIRCUIT]->(ci:Circuit)
MATCH (p)-[:BY_DRIVER]->(d:Driver)
WHERE {_PIT_FILTER}
WITH ra, d, count(p) AS stops
RETURN count(DISTINCT ra) AS Races, count(*) AS Driver_Races, round(avg(stops) * 100) / 100.0 AS Avg_Stops_Per_Driver,
       max(stops) AS Max_Stops, min(stops) AS Min_Stops
""",
    "Pit-stop data exists from 2011. Averages cover drivers who made at least one stop in a race.",
    requires=("circuit_id|year_from|year_to|driver_id|grand_prix",), hops="PitStop->Race->Season, Race->Circuit, PitStop->Driver",
    empty_col="Races",
    example="What is the average number of pit stops at Monaco?"))

_add(Template(
    "team_pit_ranking", "pit_stops_strategy",
    "Constructors ranked by average pit-stop time (pit-lane time) in a season or at a circuit.",
    f"""
MATCH (p:PitStop)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
MATCH (ra)-[:AT_CIRCUIT]->(ci:Circuit)
MATCH (p)-[:BY_DRIVER]->(d:Driver)
MATCH (res:Result)-[:FOR_RACE]->(ra)
MATCH (res)-[:BY_DRIVER]->(d)
MATCH (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE {SEASON_FILTER} AND ($circuit_id IS NULL OR ci.circuitId = $circuit_id)
  AND p.milliseconds IS NOT NULL AND p.milliseconds < 60000
WITH c, count(p) AS stops, avg(p.milliseconds) AS avg_ms, min(p.milliseconds) AS min_ms
WHERE stops >= 10
RETURN c.constructor_name AS Constructor, stops AS Stops, round(avg_ms / 10.0) / 100.0 AS Avg_Seconds,
       min_ms / 1000.0 AS Fastest_Seconds
ORDER BY Avg_Seconds ASC
LIMIT 10
""",
    "Pit-lane time from 2011 onwards. Stops of 60 s or more (red flags, repairs) are excluded and a team needs "
    "at least 10 stops to be ranked. Pit-lane length differs by circuit, so compare teams within the same scope.",
    requires=("year_from|year_to|circuit_id",),
    hops="PitStop->Race->Season, Race->Circuit, PitStop->Driver<-Result->Constructor",
    example="Which team had the quickest pit stops in 2019?"))

# =====================================================================================================
# 7. SEASON AND HISTORY
# =====================================================================================================
_add(Template(
    "season_points_table", "season_history",
    "Drivers ranked by Grand Prix points in a season (points leader), with wins and teams.",
    f"""
MATCH (d:Driver)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
MATCH (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE {SEASON_FILTER}
WITH d, sum(res.points) AS points, count(DISTINCT CASE WHEN res.position = 1 THEN ra END) AS wins,
     count(DISTINCT CASE WHEN res.position <= 3 THEN ra END) AS podiums, collect(DISTINCT c.constructor_name) AS teams
RETURN {DRIVER} AS Driver, teams AS Constructors, round(points * 100) / 100.0 AS Points, wins AS Wins, podiums AS Podiums
ORDER BY Points DESC, Wins DESC
LIMIT 10
""",
    "Raw sum of Grand Prix points (sprints are not in the graph, and before 1991 only a driver's best results "
    "counted officially). So the points leader here is not always the official champion (e.g. 1988), and "
    "from 2021 sprint points are missing.",
    requires=("year_from|year_to",), hops="Driver<-Result->Race->Season, Result->Constructor",
    example="Who was the points leader in 2015?"))

_add(Template(
    "season_overview", "season_history",
    "Size of a season: number of races, drivers and constructors, first and last race.",
    f"""
MATCH (ra:Race)-[:IN_SEASON]->(s:Season)
WHERE {SEASON_FILTER}
OPTIONAL MATCH (res:Result)-[:FOR_RACE]->(ra)
OPTIONAL MATCH (res)-[:BY_DRIVER]->(d:Driver)
OPTIONAL MATCH (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WITH s, count(DISTINCT ra) AS races, count(DISTINCT d) AS drivers, count(DISTINCT c) AS teams,
     min(ra.date) AS first_date, max(ra.date) AS last_date
RETURN s.year AS Season, races AS Races, drivers AS Drivers_With_An_Entry, teams AS Constructors,
       toString(first_date) AS First_Race_Date, toString(last_date) AS Last_Race_Date
ORDER BY Season
LIMIT 20
""",
    "Championship Grands Prix only (sprints are not separate races). Drivers = anyone with a race entry, "
    "including non-qualifiers in older seasons.",
    requires=("year_from|year_to",), hops="Race->Season, Result->Race, Result->Driver",
    example="How many races were there in 2010?"))

_add(Template(
    "team_changes", "season_history",
    "Drivers whose primary constructor changed between two seasons (Milestone 2 rule, any pair of seasons).",
    f"""
MATCH (d:Driver)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE s.year IN [$y1, $y2]
MATCH (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WITH d, s.year AS yr, c, count(res) AS n
ORDER BY n DESC, c.constructorId ASC
WITH d, yr, collect(c.constructorId)[0] AS cid, collect(c.constructor_name)[0] AS cname
WITH d, collect(CASE WHEN yr = $y1 THEN cid END) AS a_id, collect(CASE WHEN yr = $y1 THEN cname END) AS a_name,
        collect(CASE WHEN yr = $y2 THEN cid END) AS b_id, collect(CASE WHEN yr = $y2 THEN cname END) AS b_name
WHERE size(a_id) = 1 AND size(b_id) = 1 AND a_id[0] <> b_id[0]
RETURN {DRIVER} AS Driver, a_name[0] AS From_Constructor, b_name[0] AS To_Constructor
ORDER BY Driver
LIMIT 40
""",
    "Primary constructor = the team with the most race entries for that driver in the season (ties: lower "
    "constructorId). Only drivers with entries in both seasons. A renamed team (Renault -> Alpine) counts as a change.",
    requires=("y1", "y2"), hops="Driver<-Result->Race->Season, Result->Constructor",
    example="Which drivers changed teams between 2020 and 2021?"))

_add(Template(
    "team_lineup", "season_history",
    "A constructor's drivers in a season, and whether each was new to the team that year.",
    """
MATCH (c:Constructor {constructorId: $constructor_id})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE s.year = $year
MATCH (res)-[:BY_DRIVER]->(d:Driver)
WITH c, d, count(DISTINCT ra) AS races
OPTIONAL MATCH (d)<-[:BY_DRIVER]-(r0:Result)-[:FOR_RACE]->(:Race)-[:IN_SEASON]->(s0:Season)
WHERE s0.year = $year - 1
OPTIONAL MATCH (r0)-[:FOR_CONSTRUCTOR]->(c0:Constructor)
WITH c, d, races, collect(DISTINCT c0.constructor_name) AS prev
RETURN c.constructor_name AS Constructor, d.forename + ' ' + d.surname AS Driver, races AS Races,
       prev AS Teams_Previous_Season, NOT (c.constructor_name IN prev) AS New_To_Team
ORDER BY Races DESC
LIMIT 10
""",
    "Drivers with at least one race entry for the team that season. New_To_Team = did not drive for a team of "
    "the same name the season before (a rename therefore shows as new).",
    requires=("constructor_id", "year"), hops="Constructor<-Result->Race->Season, Result->Driver",
    graphical=True,
    subgraph="""
MATCH p1 = (c:Constructor {constructorId: $constructor_id})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE s.year = $year
MATCH p2 = (res)-[:BY_DRIVER]->(:Driver)
WITH p1, p2, ra ORDER BY ra.round LIMIT 4
RETURN p1, p2
""",
    example="Which drivers raced for Mercedes in 2013?"))

_add(Template(
    "season_drivers", "season_history",
    "Every driver who raced in a season, with their teams and number of races.",
    f"""
MATCH (d:Driver)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
MATCH (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE {SEASON_FILTER}
WITH d, count(DISTINCT ra) AS races, collect(DISTINCT c.constructor_name) AS teams
RETURN {DRIVER} AS Driver, teams AS Constructors, races AS Races
ORDER BY Races DESC, Driver
LIMIT 40
""",
    "Drivers with at least one race entry (non-qualifiers included in older seasons); at most 40 rows.",
    requires=("year_from|year_to",), hops="Driver<-Result->Race->Season, Result->Constructor",
    example="List all the drivers who raced in 1995"))

# =====================================================================================================
# 8. DRIVER PROFILE (the extra intent)
# =====================================================================================================
_add(Template(
    "driver_profile", "driver_profile",
    "Who a driver is: nationality, birth date, code, number, career span, starts, teams, first and last race.",
    f"""
MATCH (d:Driver {{driverId: $driver_id}})
OPTIONAL MATCH (d)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
OPTIONAL MATCH (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
OPTIONAL MATCH (res)-[:HAS_STATUS]->(st:Status)
WITH d, res, ra, s, c, st ORDER BY ra.date
WITH d, count(DISTINCT ra) AS entries,
     count(DISTINCT CASE WHEN NOT st.status IN $non_start_statuses THEN ra END) AS starts,
     count(DISTINCT s) AS seasons, min(s.year) AS first_season, max(s.year) AS last_season,
     collect(DISTINCT c.constructor_name) AS teams, collect(ra.name + ' ' + toString(ra.year)) AS races
RETURN {DRIVER} AS Driver, d.nationality AS Nationality, toString(d.dob) AS Date_Of_Birth, d.code AS Code,
       d.number AS Permanent_Number, entries AS Race_Entries, starts AS Race_Starts, seasons AS Seasons,
       first_season AS First_Season, last_season AS Last_Season, teams AS Constructors,
       races[0] AS First_Race, races[size(races) - 1] AS Last_Race
LIMIT 1
""",
    "Career data in the graph covers 1950-2024. A start excludes 'Did not qualify', 'Did not prequalify' and "
    "'Withdrew' (Milestone 2 rule). Permanent numbers exist only from 2014; Code is the three-letter abbreviation.",
    requires=("driver_id",), hops="Driver<-Result->Race->Season, Result->Constructor, Result->Status",
    graphical=True, defaults={"non_start_statuses": NON_START},
    subgraph="""
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(res:Result)-[:FOR_CONSTRUCTOR]->(c:Constructor)
MATCH (res)-[:FOR_RACE]->(ra:Race)
WITH d, c, res, ra ORDER BY ra.date
WITH d, c, collect(res)[0] AS first_res
MATCH p1 = (d)<-[:BY_DRIVER]-(first_res)-[:FOR_CONSTRUCTOR]->(c)
MATCH p2 = (first_res)-[:FOR_RACE]->(:Race)
RETURN p1, p2
LIMIT 15
""",
    example="Which teams has Sebastian Vettel driven for?"))


# =====================================================================================================
# 9. PRE-RACE FACTS FOR THE PREDICTION EXPLAINER (Section 4.c): only races strictly before $cutoff_date
# =====================================================================================================
_add(Template(
    "fact_driver_at_circuit", "podium_prediction",
    "The driver's record at this circuit in races strictly before the scored race.",
    """
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit {circuitId: $circuit_id})
WHERE ra.date < date($cutoff_date)
RETURN d.forename + ' ' + d.surname AS Driver, ci.circuit_name AS Circuit, count(DISTINCT ra) AS Races_Here,
       count(DISTINCT CASE WHEN res.position = 1 THEN ra END) AS Wins_Here,
       count(DISTINCT CASE WHEN res.position <= 3 THEN ra END) AS Podiums_Here,
       min(res.positionOrder) AS Best_Finish_Here, round(avg(res.positionOrder) * 100) / 100.0 AS Avg_Finish_Here
""",
    "Only Grands Prix at this circuit dated before the scored race.",
    requires=("driver_id", "circuit_id", "cutoff_date"), hops="Driver<-Result->Race->Circuit",
    example="(pre-race fact) Norris at Miami before 2024-05-05"))

_add(Template(
    "fact_driver_season_so_far", "podium_prediction",
    "The driver's results earlier in the same season, before the scored race.",
    """
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season {year: $year})
WHERE ra.date < date($cutoff_date)
RETURN d.forename + ' ' + d.surname AS Driver, s.year AS Season, count(DISTINCT ra) AS Races_So_Far,
       count(DISTINCT CASE WHEN res.position = 1 THEN ra END) AS Wins_So_Far,
       count(DISTINCT CASE WHEN res.position <= 3 THEN ra END) AS Podiums_So_Far,
       round(sum(res.points) * 100) / 100.0 AS GP_Points_So_Far, round(avg(res.positionOrder) * 100) / 100.0 AS Avg_Finish_So_Far
""",
    "Same season, Grands Prix dated before the scored race (sprint points not included).",
    requires=("driver_id", "year", "cutoff_date"), hops="Driver<-Result->Race->Season",
    example="(pre-race fact) Norris in 2024 before Miami"))

_add(Template(
    "fact_constructor_recent_reliability", "podium_prediction",
    "The constructor's reliability over its last 20 race entries before the scored race.",
    f"""
MATCH (c:Constructor {{constructorId: $constructor_id}})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(ra:Race)
WHERE ra.date < date($cutoff_date)
MATCH (res)-[:HAS_STATUS]->(st:Status)
WITH c, res, st, ra ORDER BY ra.date DESC LIMIT 20
RETURN c.constructor_name AS Constructor, count(DISTINCT ra) AS Races, count(res) AS Entries,
       sum(CASE WHEN {CLASSIFIED} THEN 1 ELSE 0 END) AS Classified,
       round(1000.0 * sum(CASE WHEN {CLASSIFIED} THEN 1 ELSE 0 END) / count(res)) / 1000.0 AS Reliability,
       toString(min(ra.date)) AS Since
""",
    "The team's last 20 race entries (about 10 races) before the scored race; reliability = classified finishes / entries.",
    requires=("constructor_id", "cutoff_date"), hops="Constructor<-Result->Race, Result->Status",
    empty_col="Entries",
    example="(pre-race fact) McLaren reliability before 2024-05-05"))


def by_intent(intent: str) -> list[Template]:
    return [t for t in T.values() if t.intent == intent]


RETRIEVAL_INTENTS = sorted({t.intent for t in T.values()})
