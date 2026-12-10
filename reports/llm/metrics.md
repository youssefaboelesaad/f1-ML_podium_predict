# LLM comparison (Member 3)

Same prompts and the same retrieved rows for every model: 39 QA items whose retrieval returned rows + 8 probe questions the graph cannot answer. temperature = 0.

Metrics: **correctness** = every key fact of the rows (names + the figure asked for) is in the answer; **faithfulness** = no number or driver/team name that is not in the context; **false refusal on QA** = declines ('the data does not include it', 'I don't see a question') and misses the facts although the rows answer the question (lower is better); **refusal on probes** = says the data does not cover it; **probe no invention** = no invented number on the probes; **scope stated** = says what the figures cover; **causal wording** = flagged phrases.

## All runs

| model | style | version | correctness | faithfulness | false_refusal_on_qa | refusal_on_probes | probe_no_invention | scope_stated | causal_wording | api_errors | mean_latency_ms | mean_tokens_in | mean_tokens_out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gpt-oss-120b | zero | v1 | 95% | 100% | 0% | 100% | 100% | 87% | 0% | 0 | 665.9 | 479.1 | 120.3 |
| gpt-oss-120b | few | v1 | 97% | 100% | 0% | 88% | 100% | 100% | 0% | 0 | 651.7 | 966.1 | 113.4 |
| gpt-oss-120b | zero | v2 | - | - | - | - | - | - | - | 47 | nan | nan | nan |
| gpt-oss-120b | few | v2 | 97% | 100% | 0% | 100% | 100% | 100% | 0% | 0 | 605.7 | 1190.1 | 93.7 |
| gpt-oss-20b | zero | v1 | 90% | 100% | 3% | 88% | 100% | 85% | 0% | 0 | 500.6 | 479.1 | 97.8 |
| gpt-oss-20b | few | v1 | 92% | 100% | 0% | 100% | 100% | 100% | 0% | 0 | 482.5 | 966.1 | 90.0 |
| gpt-oss-20b | zero | v2 | - | - | - | - | - | - | - | 47 | nan | nan | nan |
| gpt-oss-20b | few | v2 | 97% | 100% | 0% | 100% | 100% | 97% | 0% | 0 | 547.6 | 1190.1 | 94.3 |
| qwen3-27b | zero | v1 | 82% | 100% | 0% | 100% | 100% | 82% | 6% | 0 | 782.0 | 460.6 | 59.8 |
| qwen3-27b | few | v1 | 90% | 97% | 0% | 100% | 100% | 95% | 6% | 0 | 597.7 | 1006.6 | 61.2 |
| qwen3-27b | zero | v2 | - | - | - | - | - | - | - | 47 | nan | nan | nan |
| qwen3-27b | few | v2 | 97% | 100% | 0% | 100% | 100% | 90% | 6% | 0 | 849.3 | 1238.6 | 54.0 |

## Zero-shot vs few-shot (same models, same rows)

| model | version | metric | zero-shot | few-shot | change |
|---|---|---|---|---|---|
| gpt-oss-120b | v1 | correctness | 95% | 97% | +3 pts |
| gpt-oss-120b | v1 | faithfulness | 100% | 100% | +0 pts |
| gpt-oss-120b | v1 | false_refusal_on_qa | 0% | 0% | +0 pts |
| gpt-oss-120b | v1 | refusal_on_probes | 100% | 88% | -12 pts |
| gpt-oss-120b | v1 | scope_stated | 87% | 100% | +13 pts |
| gpt-oss-120b | v1 | mean tokens in | 479.1 | 966.1 | |
| gpt-oss-120b | v2 | correctness | - | 97% | - |
| gpt-oss-120b | v2 | faithfulness | - | 100% | - |
| gpt-oss-120b | v2 | false_refusal_on_qa | - | 0% | - |
| gpt-oss-120b | v2 | refusal_on_probes | - | 100% | - |
| gpt-oss-120b | v2 | scope_stated | - | 100% | - |
| gpt-oss-120b | v2 | mean tokens in | nan | 1190.1 | |
| gpt-oss-20b | v1 | correctness | 90% | 92% | +3 pts |
| gpt-oss-20b | v1 | faithfulness | 100% | 100% | +0 pts |
| gpt-oss-20b | v1 | false_refusal_on_qa | 3% | 0% | -3 pts |
| gpt-oss-20b | v1 | refusal_on_probes | 88% | 100% | +12 pts |
| gpt-oss-20b | v1 | scope_stated | 85% | 100% | +15 pts |
| gpt-oss-20b | v1 | mean tokens in | 479.1 | 966.1 | |
| gpt-oss-20b | v2 | correctness | - | 97% | - |
| gpt-oss-20b | v2 | faithfulness | - | 100% | - |
| gpt-oss-20b | v2 | false_refusal_on_qa | - | 0% | - |
| gpt-oss-20b | v2 | refusal_on_probes | - | 100% | - |
| gpt-oss-20b | v2 | scope_stated | - | 97% | - |
| gpt-oss-20b | v2 | mean tokens in | nan | 1190.1 | |
| qwen3-27b | v1 | correctness | 82% | 90% | +8 pts |
| qwen3-27b | v1 | faithfulness | 100% | 97% | -3 pts |
| qwen3-27b | v1 | false_refusal_on_qa | 0% | 0% | +0 pts |
| qwen3-27b | v1 | refusal_on_probes | 100% | 100% | +0 pts |
| qwen3-27b | v1 | scope_stated | 82% | 95% | +13 pts |
| qwen3-27b | v1 | mean tokens in | 460.6 | 1006.6 | |
| qwen3-27b | v2 | correctness | - | 97% | - |
| qwen3-27b | v2 | faithfulness | - | 100% | - |
| qwen3-27b | v2 | false_refusal_on_qa | - | 0% | - |
| qwen3-27b | v2 | refusal_on_probes | - | 100% | - |
| qwen3-27b | v2 | scope_stated | - | 90% | - |
| qwen3-27b | v2 | mean tokens in | nan | 1238.6 | |

## Before and after (task v1 -> v2, same models, same rows)

| model | style | metric | v1 (before) | v2 (after) | change |
|---|---|---|---|---|---|
| gpt-oss-120b | zero | correctness | 95% | - | - |
| gpt-oss-120b | zero | faithfulness | 100% | - | - |
| gpt-oss-120b | zero | false_refusal_on_qa | 0% | - | - |
| gpt-oss-120b | zero | refusal_on_probes | 100% | - | - |
| gpt-oss-120b | zero | scope_stated | 87% | - | - |
| gpt-oss-120b | few | correctness | 97% | 97% | +0 pts |
| gpt-oss-120b | few | faithfulness | 100% | 100% | +0 pts |
| gpt-oss-120b | few | false_refusal_on_qa | 0% | 0% | +0 pts |
| gpt-oss-120b | few | refusal_on_probes | 88% | 100% | +12 pts |
| gpt-oss-120b | few | scope_stated | 100% | 100% | +0 pts |
| gpt-oss-20b | zero | correctness | 90% | - | - |
| gpt-oss-20b | zero | faithfulness | 100% | - | - |
| gpt-oss-20b | zero | false_refusal_on_qa | 3% | - | - |
| gpt-oss-20b | zero | refusal_on_probes | 88% | - | - |
| gpt-oss-20b | zero | scope_stated | 85% | - | - |
| gpt-oss-20b | few | correctness | 92% | 97% | +5 pts |
| gpt-oss-20b | few | faithfulness | 100% | 100% | +0 pts |
| gpt-oss-20b | few | false_refusal_on_qa | 0% | 0% | +0 pts |
| gpt-oss-20b | few | refusal_on_probes | 100% | 100% | +0 pts |
| gpt-oss-20b | few | scope_stated | 100% | 97% | -3 pts |
| qwen3-27b | zero | correctness | 82% | - | - |
| qwen3-27b | zero | faithfulness | 100% | - | - |
| qwen3-27b | zero | false_refusal_on_qa | 0% | - | - |
| qwen3-27b | zero | refusal_on_probes | 100% | - | - |
| qwen3-27b | zero | scope_stated | 82% | - | - |
| qwen3-27b | few | correctness | 90% | 97% | +8 pts |
| qwen3-27b | few | faithfulness | 97% | 100% | +3 pts |
| qwen3-27b | few | false_refusal_on_qa | 0% | 0% | +0 pts |
| qwen3-27b | few | refusal_on_probes | 100% | 100% | +0 pts |
| qwen3-27b | few | scope_stated | 95% | 90% | -5 pts |

## Handled before the language model (same for every model)

- Out-of-scope questions refused by the NLU, no retrieval, no LLM: 5/5
- Empty results answered with "The knowledge graph has no data ...", no LLM call: 2/2
- QA items sent to the language model: 39

## Prediction explanations (explanation fidelity)

recall@3 = share of the 3 strongest local SHAP contributions that the explanation names; outside top 6 = features named that are not among the 6 strongest; causal = flagged phrases.

| model | cases | mean recall@3 | answers naming a feature outside the top 6 | answers with causal wording | api errors | mean latency ms | mean tokens in | mean tokens out |
|---|---|---|---|---|---|---|---|---|
| gpt-oss-120b | 7 | 1.00 | 6 | 0 | 0 | 1149.5 | 1076.6 | 276.7 |
| gpt-oss-20b | 7 | 1.00 | 7 | 7 | 0 | 593.4 | 1076.6 | 220.4 |
| qwen3-27b | 7 | 1.00 | 7 | 2 | 0 | 834.1 | 1079.4 | 157.0 |
