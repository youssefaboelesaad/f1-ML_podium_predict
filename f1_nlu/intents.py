"""Intent definitions for the F1 Graph-RAG assistant (Milestone 3, Member 1).

One place defines every intent: its description, which entity slots it needs, and the
example phrasings used to BUILD the classifiers.  The labelled evaluation set
(data/intent_eval_set.csv) is phrased differently from these examples.

Total: 10 intents = the 7 question families of the brief + driver_profile (the extra
one) + podium_prediction + out_of_scope.

NOTE FOR THE TEAM: Member 2 writes the Cypher templates.  The intent labels below are the
contract between the classifier and the retrieval layer, so keep them in sync.
"""
from __future__ import annotations

from dataclasses import dataclass, field

OUT_OF_SCOPE = "out_of_scope"
PODIUM_PREDICTION = "podium_prediction"
UNCERTAIN = "uncertain"  # classifier could not decide -> ask the user to rephrase


@dataclass(frozen=True)
class IntentSpec:
    label: str
    description: str
    # slot -> minimum number of entities of that type the template needs
    required: dict = field(default_factory=dict)
    # at least one slot of each group must be present (group = tuple of slot names)
    any_of: tuple = ()
    # slots the Cypher template can use; other cached slots are ignored for this intent
    uses: tuple = ()
    examples: tuple = ()


INTENTS: dict[str, IntentSpec] = {
    "driver_performance": IntentSpec(
        "driver_performance",
        "Results of one driver: season points and wins, career podiums, average finish at a circuit.",
        required={"driver": 1},
        uses=("driver", "season", "circuit", "constructor"),
        examples=(
            "How many podiums did Leclerc get in 2022?",
            "How many wins did Hamilton have at Silverstone before 2020?",
            "How many points did Verstappen score in the 2021 season?",
            "What is Fernando Alonso's career podium count?",
            "What was Vettel's average finishing position at Monza?",
            "How many races did Senna win in total?",
            "How often did Raikkonen finish in the points in 2008?",
            "What was Alonso's best finish at Spa?",
            "Show Lewis Hamilton's wins per season",
        ),
    ),
    "constructor_performance": IntentSpec(
        "constructor_performance",
        "Results and reliability of one team: season points, wins, retirements over a period.",
        any_of=(("constructor", "season"),),
        uses=("constructor", "season"),
        examples=(
            "How reliable was Williams between 2014 and 2021?",
            "How many points did Ferrari score in 2019?",
            "How many races did McLaren win in the 2010s?",
            "What is Red Bull's mechanical retirement rate since 2014?",
            "How many DNFs did Alfa Romeo have in 2023?",
            "Which team had the most engine failures in 2018?",
            "How many constructors' titles has Ferrari won?",
            "Which constructor scored the most points in 2020?",
        ),
    ),
    "head_to_head": IntentSpec(
        "head_to_head",
        "Two drivers compared, usually teammates: who finished ahead more often in shared races.",
        required={"driver": 2},
        uses=("driver", "constructor", "season"),
        examples=(
            "Who finished ahead more often, Norris or Ricciardo at McLaren?",
            "Compare Hamilton and Rosberg at Mercedes in 2016",
            "Hamilton vs Verstappen: who has more wins?",
            "Did Leclerc beat Sainz more often in 2022?",
            "How did Alonso do against Massa as teammates?",
            "Teammate battle between Vettel and Ricciardo in 2014",
            "Head to head record Senna vs Prost",
            "Who was ahead more often, Bottas or Hamilton?",
        ),
    ),
    "race_circuit_facts": IntentSpec(
        "race_circuit_facts",
        "Facts about a race or circuit: winner and podium of a Grand Prix, races held at a circuit, location.",
        any_of=(("race", "circuit"),),
        uses=("race", "circuit", "season"),
        examples=(
            "Who won the 2019 German Grand Prix?",
            "Who was on the podium at the 2021 Italian Grand Prix?",
            "Which races were held at Silverstone?",
            "Where is the Suzuka circuit located?",
            "In which country is Monza?",
            "How many Grands Prix have been held at Spa?",
            "What date was the 2022 Monaco Grand Prix?",
            "List the winners of the Monaco Grand Prix",
        ),
    ),
    "qualifying_grid": IntentSpec(
        "qualifying_grid",
        "Qualifying and starting grid: pole positions, places gained from grid to finish, Q3 appearances.",
        uses=("driver", "constructor", "circuit", "race", "season"),
        examples=(
            "Which driver gained the most places from the grid at Monza in 2021?",
            "Who took pole at the 2022 Spanish Grand Prix?",
            "How many pole positions does Hamilton have?",
            "How many times did Norris reach Q3 in 2023?",
            "Who started on the front row in Abu Dhabi 2021?",
            "What was Verstappen's average grid position in 2022?",
            "Which drivers qualified in the top three most often in 2019?",
            "Who made up the most positions after the start at Interlagos?",
        ),
    ),
    "pit_stops_strategy": IntentSpec(
        "pit_stops_strategy",
        "Pit stops and strategy: fastest stop in a race, number of stops, average stops per driver.",
        uses=("driver", "constructor", "circuit", "race", "season"),
        examples=(
            "What was the fastest pit stop at the 2023 Qatar Grand Prix?",
            "How many pit stops did Verstappen make in the 2021 Abu Dhabi Grand Prix?",
            "Which team had the quickest pit stops in 2019?",
            "What is the average number of stops per driver at Monaco?",
            "Who made the most pit stops at Spa in 2022?",
            "What was the longest pit stop in 2020?",
            "Show me the pit stop times for the 2018 Singapore Grand Prix",
            "How many stops did Hamilton make in Hungary 2019?",
        ),
    ),
    "season_history": IntentSpec(
        "season_history",
        "Season level history: championship leader, drivers per season, team changes between seasons.",
        required={"season": 1},
        uses=("season", "constructor", "driver"),
        examples=(
            "Which drivers changed teams between 2020 and 2021?",
            "Who won the drivers' championship in 2008?",
            "Who was the points leader in 2015?",
            "How many drivers competed in the 2022 season?",
            "How many races were there in 2010?",
            "Who joined Mercedes in 2013?",
            "List all the drivers who raced in 1995",
            "Who led the standings after the 2018 season?",
        ),
    ),
    "driver_profile": IntentSpec(
        "driver_profile",
        "Biographical and career-span facts about a driver: nationality, birth date, teams driven for, debut, starts.",
        required={"driver": 1},
        uses=("driver",),
        examples=(
            "What nationality is Charles Leclerc?",
            "When was Fernando Alonso born?",
            "Which teams has Sebastian Vettel driven for?",
            "When did Lando Norris make his F1 debut?",
            "How many seasons did Michael Schumacher compete in?",
            "What is Daniel Ricciardo's driver number?",
            "How many races did Schumacher enter in his career?",
            "Tell me about Kimi Raikkonen's career",
        ),
    ),
    PODIUM_PREDICTION: IntentSpec(
        PODIUM_PREDICTION,
        "Run the Milestone 1 podium model for one driver in one race and explain the prediction.",
        uses=("driver", "race", "season", "circuit", "constructor"),
        examples=(
            "Predict Norris at the 2024 Miami Grand Prix",
            "Will Verstappen finish on the podium in Monza if he starts from pole?",
            "What are the chances Leclerc gets a podium at Monaco starting P3?",
            "Run the podium model for Hamilton in Abu Dhabi 2024",
            "Podium probability for Piastri starting 5th at Silverstone",
            "Can Russell podium from P8 in Brazil?",
            "Predict whether Alonso finishes top three at Spa 2023",
            "How likely is Sainz to reach the podium from the front row?",
        ),
    ),
    OUT_OF_SCOPE: IntentSpec(
        OUT_OF_SCOPE,
        "Anything the knowledge graph cannot answer: non-F1 topics, opinions, news, money, weather, tyres.",
        examples=(
            "What's the weather like in Monaco today?",
            "Who will win the next championship?",
            "What is Hamilton's net worth?",
            "Who is dating Charles Leclerc?",
            "Tell me a joke",
            "What is the capital of France?",
            "How do I bake a chocolate cake?",
            "Who is the best driver of all time?",
            "What engine does Ferrari use this year?",
            "Why did Hamilton leave Mercedes?",
            "How much do Formula 1 tickets cost?",
            "Write me a poem about the sea",
            "Explain quantum computing",
            "How is the stock market doing?",
            "Hello",
            "Thank you",
        ),
    ),
}

IN_DOMAIN = [k for k in INTENTS if k != OUT_OF_SCOPE]
LABELS = list(INTENTS)  # 10 labels


def training_examples() -> tuple[list[str], list[str]]:
    """(texts, labels) used to build the embedding index and to guide the rule patterns."""
    texts, labels = [], []
    for label, spec in INTENTS.items():
        for ex in spec.examples:
            texts.append(ex)
            labels.append(label)
    return texts, labels
