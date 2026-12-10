# Member 4: session state, integration and the Streamlit app (Section 5)

`app.py` connects Parts 1–3 into one working system. It only **calls** the functions in
`f1_nlu/`, `f1_graph/`, `f1_predict/` and `f1_llm/` and changes none of them.
Also changed: `requirements.txt` (+ streamlit) and `.gitignore` (+ `data_raw/`).

## Setup and run

1. `pip install -r requirements.txt`, then `pip install scikit-learn==1.9.1 shap==0.54.1` (the versions the
   saved podium model was made with).
2. Put the raw Kaggle CSVs from the Milestone 1 brief (seasons up to 2024) in a folder `data_raw/` next to
   `app.py`, or set `F1_DATA_DIR`.
3. `config.txt` with the Neo4j login (`URI=`, `USERNAME=`, `PASSWORD=`). On Windows, use `neo4j+ssc://`
   if `neo4j+s://` gives a certificate error.
4. `.env` with `GROQ_API_KEY=...`

Then run `streamlit run app.py` and open `http://localhost:8501`.
`config.txt`, `.env` and `data_raw/` are not committed.

## How a chat message flows

```
message ─► Part 1  NLUPipeline.process(message, session)        intent + entities + entity cache
            ├─ "ready"       ─► Part 2  Retriever.retrieve(...)    ─► Part 3  compare_answers(...)
            │                   two answers side by side + the retrieval trace
            ├─ "prediction"  ─► Part 2  predictor.prefill(...)     ─► the prediction view opens, pre-filled
            └─ clarify / rephrase / out of scope ─► the message only, no trace
every turn ─► Part 3  log_turn(turn_record(...))  ─►  logs/turns.jsonl
```

Prediction view: `predictor.predict(...)` validates first (missing or out-of-range → no probability). It then
shows the probability, the class, the actual finish, a SHAP plot and `explain(...)` with Model A.

## Design decisions

- **Entity cache:** one per browser tab, shown in the sidebar. "New conversation" clears it.
- **Short replies are linked to their question:** see the challenge below.
- **Intent classifier:** `rule` (`NLU_MODE` in `app.py`). Change this one word if the intent comparison
  picks `embedding`.
- **Manual form uses text boxes:** Streamlit number boxes cannot be left empty, so a missing value could
  never be refused. Part 2's `validate()` refuses empty, non-numeric, non-whole and out-of-range values.
- **The user presses Predict** after checking the pre-filled values (Section 4.a).
- **Two models in the chat, three in the evaluation** (Section 3.b).

## Challenge found during testing and how it was fixed

**Problem.** After a clarifying question, the system answered a different question:
```
User: who won    Bot: Which Grand Prix (and year) or which circuit do you mean?
User: monaco     Bot: The Circuit de Monaco ... has hosted 70 Grands Prix         ✗ (circuit facts)
User: 2010       Bot: The data does not include the 2010 Monaco winner            ✗
```
**Cause.** Part 2 picks its Cypher template partly from the wording ("who won" → winners). The app sent only
the latest message ("monaco"), so Part 2 never saw "who won". The models did not hallucinate: they
answered faithfully from the wrong rows.

**Fix (in `app.py` only).** The app keeps the last full question as the topic. It sends an answer to a
clarification or a follow-up together with it ("who won monaco", "who won monaco 2010"), using the existing
`Retriever.retrieve(nlu, question=...)` argument.

**Result.** monaco → the Monaco winners list ✓, then 2010 → Mark Webber ✓. All earlier follow-ups and
clarifications still work.

## Tested on the real Aura graph and Groq (all pass)

- Follow-ups: And in 2020? / What about Norris? / 2021? / "he" keep the cache and change only the named slot.
- Clarifications: Schumacher → Michael or "first one"; who won → monaco → 2010; Compare Norris head to head.
- Refusals: weather, tyres (no trace, cache unchanged). Empty results: 2020 German GP, 2005 pit stops, 2025.
- Trace: drawing, node and edge tables, and relationship statements for graphical results; one question per intent.
- Failures: wrong Groq key → "API connection error" plus the facts; wrong Neo4j password → "could not be queried".
- Prediction: from chat (Verstappen Qatar 2021: 72%, actual P2; Norris Miami 2024: 29%, actual P1), an
  unknown race (2025, all grey), and refusals (empty, letters, 7.5, 40 cars, grid 22 of 20).
- Log: one line per turn (answers, clarifications, refusals, predictions, Predict presses), with every field
  the brief lists.