# Member 1: intent classification + entity extraction

Covers Section 1.a and the extraction half of 1.b of Milestone 3.
Section 2 (Cypher), 3 (LLM) and 5 (Streamlit) belong to Members 2-4; this module gives them a
clean contract (see "Interface" below).

```
f1_nlu/
  intents.py               the 10 intents, required entities, example phrasings used to BUILD the classifiers
  rule_classifier.py       approach 1: weighted keyword / regex / paraphrase rules + entity-count signals
  embedding_classifier.py  approach 2: cosine similarity with min score + margin (MiniLM)
  gazetteer.py, aliases.py names of drivers / teams / circuits / races, built from the Milestone 1 CSVs
  extractor.py             entity extraction, ambiguity handling, seasons, GP + year, prediction hints
  cache.py                 Session: cached intent + entities + open clarification (shown in the UI)
  pipeline.py              message -> NLUResult (follow-ups, pronouns, clarification, refusal)
data/intent_eval_set.csv   80 labelled questions (8 per intent, dev/test split), phrased differently from the examples
scripts/evaluate_intents.py  accuracy + confusion matrix for both classifiers
scripts/demo_cli.py          talk to the pipeline in a terminal
tests/                     41 unit tests + a small SYNTHETIC fixture (not real data)
```

## Run it

```bash
pip install -r requirements.txt
export F1_DATA_DIR=/path/to/the/Milestone1/csv/folder    # drivers, constructors, circuits, races, results .csv

pytest tests -q                                          # uses the synthetic fixture
python scripts/evaluate_intents.py --calibrate           # REAL numbers: MiniLM + your CSVs -> reports/
python scripts/demo_cli.py --mode embedding              # try follow-ups interactively
```

* `evaluate_intents.py` loads `sentence-transformers/all-MiniLM-L6-v2` (downloaded once, ~90 MB). If it
  cannot be loaded the script stops. `--embedder tfidf` runs an offline lexical fallback, which is
  **not** the neural approach and must not be reported as such.
* `--calibrate` picks `min_score` and `margin` on the **dev** split only; the **test** split is only reported.
* Without `F1_DATA_DIR` the scripts fall back to the tiny synthetic fixture and print a warning.
  Numbers from the fixture are for checking the code only.

## What the pipeline does

```
message -> [pending clarification?] -> entity extraction -> pronoun fill from cache
        -> intent classification (rule | embedding) -> follow-up decision
        -> merge with cache -> required-entity check -> NLUResult
```

**Intents (10).** driver_performance, constructor_performance, head_to_head, race_circuit_facts,
qualifying_grid, pit_stops_strategy, season_history (the 7 families of the brief), **driver_profile**
(the extra intent: nationality, birth date, teams driven for, debut, career span), podium_prediction,
out_of_scope.

**Rule-based.** Each intent has weighted signals (regex with paraphrase variants, plus entity counts such as
"two drivers named" -> head_to_head). The best total wins. No signal and no F1 vocabulary -> out_of_scope; a
tie, or F1 words but no intent signal -> uncertain (ask to rephrase). Every decision lists its matched signals.

**Embedding similarity (neural).** Example phrasings are embedded once with all-MiniLM-L6-v2; a message goes to
the intent of its nearest example. Below `min_score`, or within `margin` of the second-best intent, the answer
is "uncertain" and the app asks the user to rephrase. A low score is never turned into out_of_scope:
out_of_scope is a real intent with its own examples and has to win like any other. Entity names are masked
before embedding ("Hamilton" -> "driver", "2021" -> "year") so unseen names do not move the vector.
Why MiniLM: small (22M parameters), CPU-fast, trained for short-sentence similarity, free, no API key.

**Entities.** Drivers (full name, surname, a few nicknames), constructors (CSV name, auto-shortened name,
curated aliases such as "redbull", "mercedes amg"), circuits (name or city), races (Grand Prix name + year ->
`race_id`), seasons (single year, `between X and Y`, `X-Y`, `before/after/since X`, `the 2010s`). Names are
accent-insensitive, typos of 6+ letters are matched fuzzily (and still go through the ambiguity check).

**Never guessing.**
* A name that matches several records is narrowed by the seasons in the message, then by prominence (a
  candidate is chosen only if it has at least `dominance_ratio` = 10x the race entries of the next one:
  "Hamilton" -> Lewis, since Duncan Hamilton has 5 starts). Otherwise the user is asked
  ("Which Schumacher: Michael, Ralf or Mick?"). The same applies to a team name used by several teams
  ("Lotus") and to a word that is both a team and a driver ("Brabham").
* Missing required entities produce a question (`Who should I compare Hamilton with?`).
* Words that are also surnames ("pace", "hill", "max") count as drivers only when capitalised mid-sentence.

**Follow-ups and the cache.** If no new intent is named (the rule signals find none) and the message has
entities, a pronoun, or starts with "and / what about / how about", the cached intent is kept and only the slots
named in the message are replaced: "And in 2020?" replaces the season, "What about Norris?" replaces the
driver, "2021?" replaces the season, "How many points did he score in 2019?" is a new intent whose driver comes
from the cache through the pronoun. After a race question, "And in 2020?" changes the race's year. In a
head-to-head, a single new driver replaces the second one. Out-of-scope messages never touch the cache.
A clarification is stored in `session.pending`; the next message is first tried as the answer ("Michael", "the
first one", "the constructor").

## Interface for Members 2, 3 and 4

```python
from f1_nlu.gazetteer import Gazetteer
from f1_nlu.pipeline import NLUPipeline
from f1_nlu.cache import Session

pipe = NLUPipeline(Gazetteer.from_csv_dir(DATA_DIR), mode="embedding")   # or "rule"
session = Session()                                   # one per user; st.session_state in Streamlit
r = pipe.process("How many wins did Hamilton have at Silverstone before 2020?", session)
```

`r.status`: `ready` | `prediction` | `clarify` | `rephrase` | `out_of_scope`
(show `r.message` for the last three; no retrieval trace for `out_of_scope` and `rephrase`).

| field | meaning |
|---|---|
| `r.intent` | one of the 10 labels (`r.intent_source` = classifier / cache / clarification) |
| `r.params` | flat parameters for the Cypher template: `driver_id`, `driver_name`, `driver2_id`, `driver2_name`, `constructor_id`, `circuit_id`, `race_id`, `grand_prix`, `race_year`, `race_exists`, `year`, `year_from`, `year_to` (inclusive, `None` = open), `season_kind` |
| `r.entities` | typed entities with the matched text and `resolved_by` |
| `r.prefill` | `podium_prediction` only: driver, race, and typed pre-race values (`grid`, `quali_pos`, `front_row`, `pit_lane_start`) for the prediction form; anything missing stays a grey default |
| `r.cache_before / r.cache_after` | `session.snapshot()` before and after, for the sidebar |
| `r.trace`, `r.confidence`, `r.to_dict()` | for the retrieval trace and the turn log |

**Things the other members must check**
* `driver_id`, `constructor_id`, `circuit_id`, `race_id` are the Ergast ids from the Milestone 1 CSVs. If the
  Milestone 2 graph stores other ids, match on names, or tell me and I will map them.
* The intent labels are the contract with the Cypher templates. If Member 2 drops or adds an intent, change
  `f1_nlu/intents.py` (labels, required entities, examples) and the labelled set together.
* `race_exists = False` means the Grand Prix/year pair is not in `races.csv` (e.g. German GP 2020): let the
  template return no rows and say the graph has no data.
* Required entities per intent live in `INTENTS[...]` (`required`, `any_of`); change them there.

## Honest status

* The code runs and 41 unit tests pass on a small synthetic fixture. The real CSVs and the MiniLM weights
  were not reachable where this was built, so **no real accuracy number for the neural approach exists yet**:
  run `scripts/evaluate_intents.py --calibrate` and paste its table, confusion matrices (`reports/`) and
  `intent_errors.csv` into the report.
* The rule-based classifier scored 47/50 (94%) on the held-out test split the first time it was run. Three
  failures were then fixed (an ambiguous driver name was not counted as a mention; a pattern for "constructors"
  was too broad; "who is going to win" was weighted too low). After the fixes it scores 80/80 on the fixture,
  but the test split is no longer clean. Rules and questions were written by the same person, so expect
  lower numbers on questions from other people: add your own and report the honest figure.
* Known limits: the deployed classifier should be chosen from the real numbers (default `embedding`);
  "Hill or Schumacher?" at the start of a sentence drops "Hill" (sentence-initial common-word guard);
  forename-only mentions are supported only for a few nicknames; `until X` is inclusive while
  `before X` is exclusive; "last season" / "this year" are not resolved.
