# Member 2: graph retrieval (Section 2) + podium prediction and explanation (Section 4)

Also: the question-answering test set and the error analysis.

```
f1_graph/
  templates.py   37 parameterised Cypher templates (34 for 8 question intents + 3 pre-race facts for the explainer)
  router.py      intent + entities + question wording -> template (deterministic, with a reason for the trace)
  retriever.py   NLUResult -> RetrievalResult (rows, Cypher, params, scope, subgraph, empty handling, fallback text)
  executor.py    Neo4j connection (env vars or config.txt) + node/edge tables and relationship statements
f1_predict/
  features.py    the 20 pre-race features, a line-by-line port of Milestone 1 (from the CSVs, same leakage rules)
  artifact.py    the saved model file (pipeline + threshold + SHAP/LIME setup + global SHAP + data ranges)
  spec.py        manual input form: 17 inputs, ranges from the data, validation, derived features
  predictor.py   load (never fit), prefill from chat, predict, live SHAP + LIME, plots
  explain.py     pre-race graph facts, explanation prompt (persona/context/task), fallback, fidelity + causal checks
scripts/
  m1_export_cell.py    paste into the Milestone 1 notebook: saves models/podium_model.joblib
  rebuild_m1_model.py  fallback: rebuilds the same model from the CSVs, refuses to save unless the M1 numbers match
  evaluate_qa.py       QA test set -> per-stage accuracy, qa_results.csv, error_analysis.md
  run_explanations.py  the explanation cases -> SHAP PNGs, cases.md / cases.json
  intent_table.py      the "question types and examples" table for the report
data/qa_test_set.csv   60 items (51 conversations): all intents, ambiguous names, follow-ups, out-of-scope, empty results
data/explanation_cases.csv  7 cases (3 predicted podium, 4 not; data / chat-override / manual)
tests/                 test_templates.py, test_predict.py (+ falkor_kg.py: offline copy of the M2 graph)
reports/member2/        outputs of the scripts above, on the real Kaggle CSVs (see "Final run")
docs/member1_issues.md           NLU bugs found during integration
```

## Setup

```bash
pip install -r requirements.txt
export F1_DATA_DIR=/path/to/milestone1/csvs
export NEO4J_URI=neo4j://localhost:7687 NEO4J_USERNAME=neo4j NEO4J_PASSWORD=...   # or a config.txt like M2 (not committed)

# the model: preferred = run scripts/m1_export_cell.py as the last cell of the M1 notebook, put the file in models/
python scripts/rebuild_m1_model.py          # fallback only; also writes models/feature_table.pkl
pytest tests -q                             # 155 tests in the repo; graph tests need F1_DATA_DIR + `pip install falkordblite`
python scripts/evaluate_qa.py --mode rule   # against Neo4j; add --backend falkor to run without Neo4j
python scripts/run_explanations.py
python scripts/intent_table.py
```

## Interface for Member 3 (LLM) and Member 4 (app)

```python
from f1_graph.executor import Neo4jExecutor
from f1_graph.retriever import Retriever
from f1_predict.predictor import PodiumPredictor
from f1_predict.explain import pre_race_facts, explain

retriever = Retriever(Neo4jExecutor())                 # one per app (st.cache_resource)
predictor = PodiumPredictor.from_paths("models/podium_model.joblib", DATA_DIR)

r = nlu.process(message, session)                      # Member 1
if r.status == "ready":
    rr = retriever.retrieve(r)
    rr.status          # 'ok' | 'empty' (show rr.message: "The knowledge graph has no data ...") | 'error'
    rr.rows, rr.columns, rr.cypher, rr.params, rr.template_id, rr.template_reason, rr.latency_ms
    rr.scope           # what the figures cover/exclude: put it in the prompt's Context (Section 3 task)
    rr.context_text()  # compact table for the prompt
    rr.direct_reading()  # the facts without an LLM: show this when the call fails ("API connection error")
    rr.graph           # graphical results only: nodes, edges, statements "(Result {...})-[:BY_DRIVER]->(Driver {...})", patterns
elif r.status == "prediction":
    form = predictor.prefill(r.prefill)    # form.inputs, form.source[name] in user/data/default(grey)/derived, form.warnings
    out  = predictor.predict(edited_inputs, form=form, lime=True)
    if not out.ok: show out.errors            # missing / out of range: no probability
    out.probability, out.predicted_podium, out.threshold, out.context["actual_finish"]
    fig = predictor.shap_figure(out)          # st.pyplot(fig), beside the explanation
    facts = pre_race_facts(retriever, out.context)
    ex = explain(out, facts, predictor.art["global_shap"], llm_fn)   # llm_fn(prompt_text) -> str
    ex["text"], ex["error"]                   # error == "API connection error" -> text is the fallback
```

Manual input form: build widgets from `f1_predict.spec.INPUTS` (label, type, min, max, step, unit, help)
and call `predictor.predict(inputs)`. `validate()` runs inside `predict()`.

## Design decisions

**Question intents (10).** driver_performance, constructor_performance, head_to_head, race_circuit_facts,
qualifying_grid, pit_stops_strategy, season_history, driver_profile (the extra one) + podium_prediction +
out_of_scope. Each intent has 1-6 templates; `router.select` picks one from the entities present and a few
keywords ("per season", "pole", "most stops"...). Full table with an example and its result:
`reports/member2/intent_table.md`.

**Brief requirements, all checked by `tests/test_templates.py`:**
- Schema: only Milestone 2 labels, relationship types and directions, and property names.
- Parameters only: user text never enters the query string.
- Every query ends with LIMIT or an aggregation.
- Multi-hop: most templates cross 2+ hops (Result->Race->Season, Result->Race->Circuit).
- Multi-entity: 8 templates require two or more entities (two drivers, driver + race, team + season...), and most others accept optional extra filters (driver + circuit + seasons).
- 6+ new: at least 29 of the 34 question templates are new relative to the 5 Milestone 2 queries; the 5 that generalise them are season_points_table, constructor_reliability_ranking, h2h_teammates, driver_summary and team_changes.
- Answers are cross-checked against pandas, including Milestone 2 queries 2, 3 and 5 generalised.

**Empty results.** No rows, or an aggregate with zero matches, gives
"The knowledge graph has no data for that question." plus the reason when it is known: no such race,
pit stops only from 2011, qualifying only from 1994. Nothing is passed to the LLM to fill the gap.

**Scope text.** Each template carries a `scope` sentence, so the LLM can state what the figures cover.
Examples: Grand Prix points only (sprints are not in the graph); the points leader is not always the
official champion; Starts_From_Pole vs Qualifying_P1 differ on sprint weekends.

**Prediction.** The feature code reproduces Milestone 1 exactly:
- Same row counts: 24,724 rows; 6,821 / 779 / 1,356 train / validation / test.
- Same model results: validation PR-AUC 0.732, threshold 0.30, test PR-AUC 0.723 (F1 0.670).
- Same explanation: the Milestone 1 case (Verstappen, Qatar 2021) gives p = 0.72 with the same top SHAP features.

How the parts fit:
- **Standings.** They are not in the graph, so they come from the CSVs. The Milestone 2 schema is unchanged.
- **Chat mode.** It starts from the real pre-race row when the race is in the data. Anything the user typed overrides it ("starting P10").
- **Unknown race.** A race that is not in the data (e.g. 2025) shows grey defaults for the user to fill in.
- **SHAP.** It uses the full training background. Newer shap subsamples 100 rows, which shifts the base value away from Milestone 1.
- **LIME.** Same setup as Milestone 1; it stays unfaithful for some rows, as Milestone 1 already found.

**Explanation.** The prompt has three parts:
- **Persona:** an F1 data analyst.
- **Context:** feature values, the top 3 up and top 3 down contributions, Milestone 1 global SHAP, and graph facts dated before the race.
- **Task:** non-technical wording, no causal claims, nothing invented.

How effect sizes are written:
- About ±N probability points when the shift is visible.
- An odds multiplier ("about 3× less likely") when the probability is tiny. Otherwise every effect would show as "0 points".

The checks `explanation_fidelity` and `causal_flags` are ready for Member 3's metrics.

## Final run (10 Dec): real data, real app

Everything below was run on the real Kaggle CSVs in `data_raw/`. The table sizes are exactly those of the
brief: 1,125 races, 26,759 results, 10,494 qualifying, 11,371 pit stops, 861 drivers.

- **Graph:** Aura was not reachable from the build machine. The graph was rebuilt from `data_raw` with the
  Milestone 2 schema (51,113 nodes, 163,510 relationships) in FalkorDB (`tests/falkor_kg.py`), which runs
  the same Cypher text.
- **Tests:** `pytest tests -q` gives **155 passed, 0 skipped**.
- **Model:** `models/podium_model.joblib` was rebuilt from `data_raw` by `scripts/rebuild_m1_model.py`. It
  matches Milestone 1 exactly: rows 6,821 / 779 / 1,356; validation PR-AUC 0.732; threshold 0.30; test
  PR-AUC 0.723. Verstappen at Qatar 2021 gives 0.72.
- **QA set:** 53/60 end to end (88%). Failures: 7 intent, 0 entity, **0 retrieval**. See `reports/member2/error_analysis.md`.
- **Explanations:** all 7 cases run (3 predicted podium, 4 not); fidelity recall@3 = 1.0.
- **App:** `app.py` was run headless on the same graph. Verified: Monza count, follow-ups, out-of-scope,
  empty result, the Senna/Prost double clarification, and Predict (Norris Miami 2024: 29%, actual P1).
  With no LLM reachable it shows "API connection error" plus the facts.

**Integration fix: race counts.** "How many races were held at Monza?" ran `race_list`. That template
returns only the most recent rows, so a model answered "10" when the real total is 74. Two changes:
- A new `race_count` template (an aggregation, with an optional season filter) answers "how many races /
  Grands Prix / times" questions.
- `race_list` now carries `Total_Races` on every row, so a model is never left counting the rows it was shown.

Example for the error analysis: the model faithfully counted the rows it was given, but the rows were the
wrong ones. The fix belongs in retrieval, not in the prompt.

**Rerun on Aura before the evaluation (optional):**
`python scripts/evaluate_qa.py --mode rule`. The numbers should be identical; if any row differs, the graph
differs from the Milestone 2 brief.

## Statements for the final README
- **Pre-race features:** `f1_predict/features.py` computes them from the Milestone 1 CSVs with the Milestone 1 rules:
  - Form uses earlier races only (shift(1)), and standings come from the previous round.
  - Qualifying fills use the same race only.
  - Indy 500 races and non-starters are excluded; a pit-lane start goes to the back of the grid.
  - The model is loaded from file, never retrained in the app.
- **Graph schema:** unchanged. No label, relationship or property was renamed, removed or added.
- **Refused questions:**
  - Anything outside Formula 1.
  - F1 questions the graph cannot answer: tyres, weather, money, opinions, news, future results, lap times, sprint results, official standings tables.
  - Questions whose entities do not exist in 1950-2024: these get "the knowledge graph has no data".
