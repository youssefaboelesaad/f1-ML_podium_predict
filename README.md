# F1 Graph-RAG Assistant (Milestone 3, Team 78)

A Streamlit assistant that answers Formula 1 questions (1950-2024) **only from our Milestone 2 Neo4j
knowledge graph**, predicts podium finishes with our **saved Milestone 1 model**, and uses a language
model only to put the retrieved facts into words.

Team 78: Youssef Mohamed Medhat, Ahmed Raef, Nour Elnaggar, Bahaaeldin Mohamed.
The report is in [`docs/Milestone3 report Team78.docx`](docs/).

```
message ─► Part 1  intent + entities + session cache        (f1_nlu/)
            ├─ ready       ─► Part 2  Cypher template on Neo4j   (f1_graph/)  ─► Part 3  LLM answer (f1_llm/)
            ├─ prediction  ─► Part 2  saved model + SHAP          (f1_predict/) ─► Part 3  LLM explanation
            └─ clarify / out of scope ─► a message only, no retrieval
         ─► Part 4  Streamlit app: two answers side by side, retrieval trace, prediction view, turn log (app.py)
```

## 1. Setup

Requires **Python 3.10 or newer** (tested with 3.12; scikit-learn 1.9.1 needs it).

```bash
python3.12 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install scikit-learn==1.9.1 shap==0.54.1   # the versions the saved podium model was written with
```

Three things are **not** in the repository and must be added next to `app.py`:

| What | Where | Content |
|---|---|---|
| The Kaggle CSVs (Formula 1 World Championship 1950-2024) | `data_raw/` | `races.csv`, `results.csv`, `drivers.csv`, ... (or set `F1_DATA_DIR`) |
| Neo4j login | `config.txt` | `URI=neo4j+s://...`, `USERNAME=neo4j`, `PASSWORD=...` (on Windows, `neo4j+ssc://` if `neo4j+s://` gives a certificate error) |
| Groq API key | `.env` | `GROQ_API_KEY=gsk_...` (free key: console.groq.com/keys) |

The Neo4j instance must be the Milestone 2 graph (51,113 nodes, 163,510 relationships) and must be running.

## 2. Run the application

```bash
streamlit run app.py          # then open http://localhost:8501
```

* **Chat:** ask a question; two models answer side by side; the retrieval trace (intent, entities, template,
  Cypher, parameters, rows, and a subgraph drawing for graphical results) is under each answer.
  Follow-ups ("And in 2020?") and clarifications ("Which Schumacher?") use the session cache shown in the sidebar.
* **Prediction:** "Predict Norris at the 2024 Miami Grand Prix" opens the prediction view pre-filled, or use the
  manual form. Press **Predict** to see the probability, the class, the actual finish, a SHAP plot and the explanation.
* If the LLM call fails, the app shows only "API connection error" and a direct reading of the retrieved rows.
* Every turn is logged to `logs/turns.jsonl`.

## 3. Tests and evaluation (reproduce the report)

```bash
export F1_DATA_DIR=data_raw                                     # Windows: set F1_DATA_DIR=data_raw
pytest tests -q                                                 # 156 tests
python scripts/evaluate_intents.py --calibrate --out reports/intents   # rule vs MiniLM: accuracy + confusion matrices
python scripts/evaluate_qa.py --mode rule --out reports/member2        # QA test set (60 items) + error analysis by stage
python scripts/run_explanations.py --out reports/member2/explanations   # 7 explanation cases + SHAP plots
python scripts/intent_table.py --out reports/member2                    # question types table
# LLM comparison: freeze the rows from Neo4j, then run the models (answers are cached)
python scripts/evaluate_llm.py --refreeze --backend neo4j --mode rule --dry-run --styles zero few --versions v1
python scripts/evaluate_llm.py --styles zero few --versions v1
python scripts/evaluate_llm.py --styles few --versions v2 --explanations
python scripts/evaluate_llm.py --styles zero few --versions v1 v2 --explanations --score-only
python scripts/evaluate_qa.py --mode rule --answers reports/llm/llm_answers.csv --out reports/member2
```

| Result | File |
|---|---|
| Intent classifier comparison (Section 1.a) | `reports/intents/README.md`, `confusion_*.png` |
| Question types, templates and results | `reports/member2/intent_table.md` |
| QA test set results and error analysis | `reports/member2/qa_summary.json`, `error_analysis.md` |
| Explanation cases | `reports/member2/explanations/cases.md` |
| LLM comparison, zero vs few-shot, before/after, explanation fidelity | `reports/llm/metrics.md`, `llm_failures.md` |
| Qualitative sheet (two raters, filled by hand) | `reports/llm/qualitative_sheet.csv` |

Test sets: `data/intent_eval_set.csv` (80 labelled intents), `data/qa_test_set.csv` (60 QA items),
`data/llm_probe_set.csv` (8 questions the graph cannot answer), `data/explanation_cases.csv` (7 cases).

## 4. How the pre-race features are computed

`f1_predict/features.py` computes the 20 model features from the Milestone 1 CSVs, line by line as in the
Milestone 1 notebook, with its leakage rules:

* **Form** (driver podium rate, average finish, team form, team car-failure rate) uses **earlier races only**.
* **Standings** (points share, wins so far) are the standings **after the previous round** of the same season.
  They are not in the knowledge graph, so they come from the CSVs.
* **Qualifying** gaps and fills use the **same race only** (known before the start).
* Indy 500 races and non-starters are excluded; a pit-lane start is placed at the back of the grid.

The model (logistic regression, C = 0.1, threshold 0.30) is **loaded** from `models/podium_model.joblib`; the app
never retrains it. SHAP is computed live with the Milestone 1 setup.

## 5. The graph schema is unchanged

The Milestone 2 schema is used exactly as built: no label, relationship type or property was renamed,
removed or added. All retrieval goes through 37 parameterised Cypher templates (`f1_graph/templates.py`);
user text never enters a query string, and every query ends with `LIMIT` or an aggregation.

## 6. Questions that are refused

* **Not about Formula 1** (weather, recipes, general knowledge): refused by the intent classifier, with no retrieval.
* **F1 questions the graph cannot answer**: tyres, race weather, money and prize money, team principals, opinions
  ("greatest driver ever"), news, future results, lap times and fastest laps, sprint results, official standings tables.
  The model says the data does not include it and invents nothing.
* **Names, races or seasons not in 1950-2024** (e.g. the 2020 German Grand Prix): "The knowledge graph has no data
  for that question", with the reason when known; no model is called.
* **Ambiguous or missing names** are not refused but clarified ("Which Schumacher: Michael, Ralf or Mick?").

## 7. Repository layout

```
app.py                Streamlit application (Part 4)
f1_nlu/               intent classifiers (rule-based + MiniLM), entity extraction, session cache (Part 1)
f1_graph/             Cypher templates, router, retriever, Neo4j executor (Part 2)
f1_predict/           pre-race features, saved-model loading, validation, SHAP/LIME, explanation prompt (Part 2)
f1_llm/               prompts, model client, answers, metrics (Part 3)
scripts/              evaluation scripts, demos, model export/rebuild
data/                 test sets
models/               saved podium model
reports/              evaluation outputs used in the report
docs/                 the report, notes and bug-fix diff
tests/                unit and integration tests
MEMBER1-4.md          each member's design notes
```
