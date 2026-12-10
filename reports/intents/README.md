# Intent classification results (Section 1.a)

80 labelled questions (`data/intent_eval_set.csv`), 8 per intent: 30 dev + 50 test. Strict accuracy counts
"uncertain" (the app asks the user to rephrase) as wrong.

| classifier | dev (30) | test (50) | all (80) | coverage (test) |
|---|---|---|---|---|
| Rule-based (keywords + regex + entity counts) | 100.0% | 100.0% | 100.0% | 100.0% |
| Embedding similarity (all-MiniLM-L6-v2) | 76.7% | 68.0% | 71.2% | 84.0% |

**Deployed: rule-based**, the more accurate classifier on the same questions (`NLU_MODE = "rule"` in `app.py`).

**Fairness note.** The rule patterns were refined while looking at these 80 questions, so 100% is optimistic.
On the separately written QA set (52 stand-alone questions it was never tuned on), the rule-based classifier
scores **86.5%** strict. 6 of the misses are "please rephrase" (safe:
the app asks again), and accuracy on the questions it did answer is 97.8%. See
`rule_based_heldout_qa.csv`.

**Embedding settings:** min score 0.45, margin 0.02 (margin set by hand; calibration on dev
picked 0.000, which switches the margin check off). MiniLM gets 23 of the 80 questions wrong: 11
are "uncertain" (asks to rephrase) and 12 go to a wrong intent, spread across many intent pairs; see
`confusion_embedding.png` and `intent_errors.csv`.

**Files.** `confusion_rule_based.png/.csv` and `per_intent_rule_based.csv` were rerun on the final code.
`confusion_embedding.png/.csv`, `per_intent_embedding.csv` and `intent_errors.csv` come from Member 1's MiniLM
run on Kaggle. MiniLM could not be downloaded where the final rerun was done. The results are still exact for
the final code: the masked text MiniLM receives is identical before and after the final bug fixes, for all 80
questions and all 89 training examples, so its predictions cannot have changed.
