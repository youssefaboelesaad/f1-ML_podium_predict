# Read before running the LLM evaluation (10 Dec)

The earlier run (`reports/llm_fixture_run`, now removed) used `tests/fixtures/llm_contexts.json`. Those rows
were copied from a report file that keeps only the first 5 rows of each result, so the models answered from
cut lists. Example: 5 of Räikkönen's 19 seasons, and 5 of 10 teams in the 2016 points table. Its metrics
cannot go in the report.

`contexts.json` here was frozen from the real Kaggle CSVs with the deployed NLU (`--mode rule`), complete
rows included. `cache/` holds the real Groq answers from the earlier run; the 45 whose prompts are
unchanged are reused automatically.

Run, from the repo root (Groq key in .env):

    # optional: freeze again from your Aura graph instead (should give the same rows)
    python scripts/evaluate_llm.py --refreeze --backend neo4j --mode rule --dry-run --styles zero few --versions v1
    # 1. before: zero-shot and few-shot, task v1        2. after: few-shot v2 + the explanation cases
    python scripts/evaluate_llm.py --styles zero few --versions v1
    python scripts/evaluate_llm.py --styles few --versions v2 --explanations
    # 3. one report from the cache                      4. answers into the error analysis
    python scripts/evaluate_llm.py --styles zero few --versions v1 v2 --explanations --score-only
    python scripts/evaluate_qa.py --mode rule --answers reports/llm/llm_answers.csv --out reports/member2

Always pass `--mode rule`: the script's default is `embedding`, but the app deploys `rule`.
