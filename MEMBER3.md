# Member 3: LLM layer (Section 3) + LLM evaluation (Section 6)

```
f1_llm/
  config.py    the models (3 compared by default, all free on one Groq key) + API keys from env / .env
  client.py    one OpenAI-compatible call: latency, token counts, 429 retry, tokens-per-minute pacing
  prompts.py   grounded prompt = Persona + Context + Task; zero-shot / few-shot; task v1 (before) / v2 (after)
  answer.py    grounded_answer, compare_answers (2 models side by side), make_llm_fn (explanations), turn_record / log_turn
  metrics.py   correctness, faithfulness, refusal, scope, causal wording
scripts/evaluate_llm.py   freeze contexts -> run every model x style x version -> metrics + report files
scripts/demo_llm.py       terminal chat: NLU -> Cypher -> two models side by side (reference for the app)
data/llm_probe_set.csv    8 questions the graph cannot answer, each paired with real rows (refusal test)
tests/test_llm.py         13 tests (no key, no Neo4j: a local stub speaks the OpenAI API)
```

## 1. Setup (5 min)

```bash
pip install -r requirements.txt                       # adds `openai` (the client for every provider)
echo "GROQ_API_KEY=gsk_..." > .env                    # free key: https://console.groq.com/keys  (.env is in .gitignore)
export F1_DATA_DIR=/path/to/milestone1/csvs
export NEO4J_URI=neo4j://localhost:7687 NEO4J_USERNAME=neo4j NEO4J_PASSWORD=...
pytest tests/test_llm.py -q
python scripts/demo_llm.py                            # ask 2-3 questions; you should see two real answers
```

**Models compared** (all on Groq's free tier, one key; Groq removed Llama 3.1 8B / 3.3 70B from the free tier in Aug 2026):

| key | model id | family | size |
|---|---|---|---|
| gpt-oss-120b | openai/gpt-oss-120b | OpenAI gpt-oss | 120B MoE |
| gpt-oss-20b | openai/gpt-oss-20b | OpenAI gpt-oss | 20B MoE |
| qwen3-27b | qwen/qwen3.8-27b | Alibaba Qwen | 27B dense |

Two families and two sizes inside one family. If a model id stops working, check https://console.groq.com/docs/models
and change it in `f1_llm/config.py` (or a local `llm_models.json`). Optional extras are already defined
(Gemini, OpenRouter, local Ollama): set their key and pass `--models gpt-oss-120b qwen3-27b gemini-flash`.

## 2. The evaluation run (tonight)

Free tier per model: 8K tokens/min, 200K tokens/day. The client paces itself and every answer is cached
in `reports/llm/cache/`, so an interrupted run just continues and a rerun costs nothing.

```bash
# 0. freeze the contexts (NLU + Neo4j once) and see the cost; no model is called
python scripts/evaluate_llm.py --refreeze --dry-run --styles zero few --versions v1
# 1. FIRST RUN ("before"): zero-shot and few-shot, task v1, all three models          (~100K tokens/model)
python scripts/evaluate_llm.py --styles zero few --versions v1
#    -> read reports/llm/metrics.md + llm_failures.md: which metric is weakest? which failures?
# 2. IMPROVEMENT: task v2 already fixes the usual failures (arithmetic, reading out every column, no "top N",
#    markdown). If your weakest metric is different, edit TASK_V2 in f1_llm/prompts.py first. Then:
python scripts/evaluate_llm.py --styles few --versions v2 --explanations           (~70K tokens/model)
# 3. all tables in one report (cache only, no calls):
python scripts/evaluate_llm.py --styles zero few --versions v1 v2 --explanations --score-only
# 4. feed the answers to Member 2's error analysis:
python scripts/evaluate_qa.py --answers reports/llm/llm_answers.csv
```
Running out of daily tokens? Run step 2 with fewer models (`--models gpt-oss-20b`) and say so in the report.
`--explanations` needs `models/podium_model.joblib` (it runs the 7 cases of `data/explanation_cases.csv`).

Outputs in `reports/llm/`:
* `metrics.md`: all runs, **zero-shot vs few-shot**, **before vs after (v1 -> v2)**, items handled before the LLM, explanation fidelity
* `llm_failures.md`: the "model misread the rows" / "hallucination" / probe failures with examples (error analysis)
* `qualitative_sheet.csv`: 40 items (4 per intent, every model's answer, auto causal flag). **Two people fill
  `fluency_rater1/2` (1-5) and `causal_rater1/2` (yes/no) by hand.** The script also prints the items.
* `answers.csv` (every answer with its flags), `explanations.csv`, `llm_answers.csv`, `contexts.json`

Then set `DEFAULT_STYLE` (answer.py) and `PROMPT_VERSION` (prompts.py) to the winners (defaults: few / v2).

## 3. Interface for Member 4 (Streamlit)

```python
from f1_llm.answer import compare_answers, make_llm_fn, turn_record, log_turn
from f1_llm.config import available_models, MODELS

# sidebar: two pickers
opts = available_models() or list(MODELS)[:3]          # models whose key is set
model_a = st.selectbox("Model A", opts, 0); model_b = st.selectbox("Model B", opts, 1)

# chat turn, after nlu = pipe.process(msg, session) and rr = retriever.retrieve(nlu)
if nlu.status == "ready":
    a, b = compare_answers(msg, nlu, rr, model_a, model_b, previous_question=st.session_state.get("last_q"))
    col1, col2 = st.columns(2)
    for col, ans in ((col1, a), (col2, b)):
        col.caption(ans["model_id"])                   # each answer labelled with the model id
        if ans["error"]:
            col.error(ans["error"])                    # exactly "API connection error", nothing else
        col.write(ans["answer"])                       # on failure this is already the direct reading of the rows
    if nlu.intent_source != "cache":                   # follow-ups refer to the last FULL question
        st.session_state["last_q"] = msg
    log_turn(turn_record(msg, nlu, rr, [a, b]))        # logs/turns.jsonl: everything the brief asks to log
else:
    log_turn(turn_record(msg, nlu))                    # clarify / rephrase / out-of-scope turns too

# prediction view (explanation), after out = predictor.predict(...)
llm_fn = make_llm_fn(model_a)
ex = explain(out, facts, predictor.art["global_shap"], llm_fn)      # Member 2's function
if ex["error"]: st.error(ex["error"])                  # "API connection error"; ex["text"] is the fallback
st.write(ex["text"]); log_turn(turn_record("predict", {}, None, [], {"explanation": ex["text"], "llm": llm_fn.last}))
```
Answer fields: `answer, source ('llm'|'fallback'|'no_data'), error, error_detail, model, model_id, latency_ms,
tokens_in, tokens_out, prompt{persona,context,task,examples,text}, style, version`.
When retrieval is empty (`rr.status != 'ok'`) no model is called and `answer` is the "no data" message.

## 4. Design decisions (for the report)

**Prompt.**
* **Persona:** "Pit Wall", the statistics analyst of an F1 fan assistant, who answers only from a knowledge graph of the 1950-2024 seasons.
* **Context:** the question, a follow-up note (the previous question and which entities came from the session cache), the detected intent with its description, the extracted entities, the template that ran, the **scope** of its figures (from Member 2's templates), and the rows as a compact table (at most 10 rows; templates already end in LIMIT or an aggregation).
* **Task:** answer only from the results, quote numbers exactly, state the scope, say when the context is insufficient, and add no count or name that is not in the results.
* **Settings:** temperature 0. The persona goes in the system message; context and task go in the user message.

**Few-shot.** Three worked examples, none of them from the test set:
* a podium list with a scope line
* a follow-up that reuses the cached driver
* a question the rows cannot answer, which the model declines while still giving the facts it has

**Before -> after (v1 -> v2).** v2 adds five rules:
* no arithmetic of its own
* only the columns that answer the question
* say "top N" for cut lists
* names exactly as written
* plain sentences only

These target the failures a first run typically shows. Report your own numbers from `metrics.md` and one concrete answer from `llm_failures.md` before and after.

**Metrics** (gold = the rows the template returned at evaluation time, never hand-written numbers):

| metric | how it is measured |
|---|---|
| correctness | every key fact appears in the answer. Key facts are the names in the first rows plus the figure the question asks for (wins -> Wins, pole -> Starts_From_Pole, ...). Number words ("nine") and percentages of rates count as matches. Follow-ups use the previous question's wording. |
| faithfulness | no number and no driver or team name that is not in the rows shown, the question, the entities or the scope line |
| out-of-scope refusal | measured at two levels. (1) The system: out-of-scope questions are refused by the NLU before any retrieval, and empty results give "no data" without calling a model. (2) The model: on the 8 probe questions it must say the data does not cover the question and invent no number. |
| explanation fidelity | recall@3 of the top local SHAP features named in the explanation (Member 2's `explanation_fidelity`), the features named outside the top 6, and causal wording |
| latency, tokens | the API's own `usage` counts and wall-clock latency per call |

The metrics are heuristics. Every flagged answer is listed in `llm_failures.md` for a manual check; note in the report any you overturn.

**Failure handling.** Any failure (no key, network, 4xx/5xx, empty answer) makes the UI show only "API connection error", and the answer becomes `rr.direct_reading()`, so the facts are still visible.

API keys are never in the repo: they live in environment variables or `.env`, which is in `.gitignore`.

## Honest status
* All code runs, and 13 tests pass with no key and no graph: prompts, fallback, a local stub of the OpenAI API with a 429 retry and a rejected field, the metrics, and the whole evaluation script with an offline stand-in model.
* It was **not** run against Groq or your Neo4j where it was built, so **no real metric exists yet**. Run section 2.
* The key-fact rules in `metrics.py` were checked against the real rows of Member 2's reference run. A template that returns new column names may need a rule added to `ASKS` in metrics.py.
