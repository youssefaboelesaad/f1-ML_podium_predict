# Notes for Member 1 (intent classification + entity extraction)

**Update, 10 Dec.** Bugs 1, 2 and 3 below were fixed by Member 2 during final integration, because they
broke answers in the app:
- `aliases.py`: `driver` / `drivers` added to `COLLISION_WORDS`.
- `pipeline.py`: the plural "winners" no longer requires a year; all queued clarifications are asked in turn.

Also added: "How many wins did he have?" with nothing cached now asks "Which driver do you mean?", and a bare
name ("hamilton") gets "What would you like to know about Lewis Hamilton?", with a new test in
`tests/test_nlu.py`. The whole diff is in `docs/member1_fixes.diff`. All your tests still pass. Bug 4,
bug 5 and the coverage items are still open.

These came out of the Member 2 integration and the QA test set (`data/qa_test_set.csv`, run with
`scripts/evaluate_qa.py`). All failures in that run happen in the NLU stage; the retrieval layer has
none. Each issue below can be reproduced with one line in `scripts/demo_cli.py --mode rule`.

## Bugs

| # | Input | What happens | Cause / suggested fix |
|---|---|---|---|
| 1 | "On average how many pit stops does each **driver** make at Silverstone?" | extracts the driver **Paddy Driver** (1960s), so the answer is filtered to him | lower-case `driver` is a surname. Add `driver` (and `drivers`) to `COLLISION_WORDS` in `aliases.py` |
| 2 | "Senna vs Prost head to head" -> "Ayrton" | replies "Which driver should I compare Ayrton Senna with?" | "Prost" is also a constructor (Prost Grand Prix 1997-2001), so there are **two** clarifications; `pipeline.process` asks only `ex.clarifications[0]` and the second is lost. Keep the remaining clarifications in `session.pending` and ask the next one after the first is answered |
| 3 | "List the winners of the Monaco Grand Prix" | asks "Which year's Monaco Grand Prix do you mean?" | `YEAR_NEEDED_RX` contains `winners of`; a plural "winners" means all years. Keep the year check only for singular `who won` / `winner` |
| 4 | a pending clarification, then a **new full question** (e.g. "Who has won the most races at Monza?" -> rephrase... then "Who took pole at the 2022 Spanish Grand Prix?") | the new question can be swallowed as the answer to the old clarification and inherits the old intent | in `_answer_pending`, if the reply is longer than ~4 tokens and the rule classifier names an intent, treat it as a new question |
| 5 | `driver_performance` / `head_to_head` with a race ("How did Russell do in the 2021 Belgian GP?") | `r.params` drops the race because `INTENTS[...].uses` has no `race` | Member 2 builds the parameters from `r.entities` (`params_from_nlu`), so retrieval works, but please add `"race"` to `uses` of both intents so `r.params` is consistent |

## Rule-classifier coverage (questions phrased by someone else)

On the 57-item QA set written by Member 2 the rule classifier returns `rephrase` or a wrong intent for:
"How did Russell do in the 2021 Belgian Grand Prix?", "Who were the top three at the 2021 Italian
Grand Prix?", "Who has the most victories at Silverstone?", "Which Grands Prix took place at Spa?",
"Who topped the points table in 2012?", "Who has won the most races at Monza?" (the `has` breaks
`who won`), "Who joined Mercedes in 2013?", "Which teams did Michael Schumacher race for?" (goes to
`constructor_performance`).

This is the honest number the report needs: the 100% on `intent_eval_set.csv` came after tuning on
it. Suggested: add these phrasings to the paraphrase patterns, then report the QA-set figure
(`reports/qa_summary.json`) beside the eval-set figure, and say which was used for tuning.

## Deployment choice

The README still defaults to `mode="embedding"`, but the measured numbers favour the rule-based
classifier (test 100% vs 68%, out-of-scope recall 2/8 for embedding). Deploy `mode="rule"` and
justify it in the report with the confusion matrices. Also note that calibration picked
`margin=0.000` (no margin check at all) and the final run used `margin=0.02` set by hand.

## Intent classifier results (done, 10 Dec)

`reports/intents/` holds the Section 1.a results for the report: the accuracy table, both confusion matrices,
the held-out check, and a README that explains where each number comes from. Nothing needs to be rerun.
If MiniLM is available, `python scripts/evaluate_intents.py --calibrate --out reports/intents` may be rerun
as a confirmation; it should give the same numbers.
