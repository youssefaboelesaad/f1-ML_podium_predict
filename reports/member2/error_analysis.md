# Error analysis (QA test set, 60 items, NLU mode = rule, graph = neo4j)

End to end correct: **53/60** (88%). A failure is counted at the first stage that went wrong.

| stage | failures |
|---|---|
| intent | 7 |
| entity | 0 |
| query | 0 |

## intent (7)

- **#4** "How did Russell do in the 2021 Belgian Grand Prix?": expected ready/driver_performance/driver_race_result, got rephrase/None/-; params {"driver_id": [847, null], "race_id": [1063, null]}; NLU said: "I'm not sure what you want to know. Could you rephrase the question? For example: "How man"
- **#19** "Who were the top three at the 2021 Italian Grand Prix?": expected ready/race_circuit_facts/race_result, got rephrase/None/-; params {"race_id": [1065, null]}; NLU said: "I'm not sure what you want to know. Could you rephrase the question? For example: "How man"
- **#21** "Who has the most victories at Silverstone?": expected ready/race_circuit_facts/most_wins_at, got rephrase/None/-; params {"circuit_id": [9, null]}; NLU said: "I'm not sure what you want to know. Could you rephrase the question? For example: "How man"
- **#22** "Which Grands Prix took place at Spa?": expected ready/race_circuit_facts/race_list, got rephrase/None/-; params {"circuit_id": [13, null]}; NLU said: "I'm not sure what you want to know. Could you rephrase the question? For example: "How man"
- **#35** "Who topped the points table in 2012?": expected ready/season_history/season_points_table, got rephrase/None/-; params {"year_from": [2012, null], "year_to": [2012, null]}; NLU said: "I'm not sure what you want to know. Could you rephrase the question? For example: "How man"
- **#41** "Which teams did Michael Schumacher race for?": expected ready/driver_profile/driver_profile, got clarify/constructor_performance/-; NLU said: "Which team or which season do you mean?"
- **#55** "Who has won the most races at Monza?": expected ready/race_circuit_facts/most_wins_at, got rephrase/None/-; params {"circuit_id": [14, null]}; NLU said: "I'm not sure what you want to know. Could you rephrase the question? For example: "How man"
