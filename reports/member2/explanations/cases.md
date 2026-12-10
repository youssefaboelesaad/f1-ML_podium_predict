# Prediction explanation cases

## e01: Norris, 2024 Miami GP: just under the threshold (no podium predicted) but he won - a borderline miss

- **Lando Norris**, 2024 Miami Grand Prix (McLaren) | probability **29%** -> NO PODIUM (threshold 30%) | actual finish P1
- pushes up: team_best_finish_last5 (+11 pts), quali_pos (+10 pts), grid (+9 pts)
- pushes down: front_row (-1 pts), no_quali_time (-1 pts), team_podiums_last5 (-1 pts)
- LIME local model 0.22 vs real 0.29
- facts: fact_driver_at_circuit; fact_driver_season_so_far; fact_constructor_recent_reliability
- explanation (fallback (no model configured)): The model gives Lando Norris a 29% chance of a podium in the 2024 Miami Grand Prix, so it predicts no podium (threshold 30%). It leans towards a podium mostly on team's recent best finishes (4, about +11 points), qualifying position (5, about +10 points) and grid position (5, about +9 points). Before this race he had 0 wins and 0 podiums in 2 races at Miami International Autodrome. These are the inputs the model relies on; a large contribution is not proof of what decides a podium.
- fidelity recall@3 = 1.0, causal flags = none
- SHAP plot: `e01_shap.png`

## e02: Verstappen, 2023 Japanese GP: strong podium prediction

- **Max Verstappen**, 2023 Japanese Grand Prix (Red Bull) | probability **92%** -> PODIUM (threshold 30%) | actual finish P1
- pushes up: team_best_finish_last5 (+10 pts), drv_wins_before (+9 pts), quali_pos (+9 pts)
- pushes down: team_podiums_last5 (-2 pts), con_wins_before (-1 pts), team_mech_rate_last10 (-0 pts)
- LIME local model 0.27 vs real 0.92
- facts: fact_driver_at_circuit; fact_driver_season_so_far; fact_constructor_recent_reliability
- explanation (fallback (no model configured)): The model gives Max Verstappen a 92% chance of a podium in the 2023 Japanese Grand Prix, so it predicts a podium (threshold 30%). It leans towards a podium mostly on team's recent best finishes (1.80, about +10 points), wins so far this season (12, about +9 points) and qualifying position (1, about +9 points). Pulling the other way: team podiums in the last 5 races (7, about -2 points) and team wins so far this season (14, about 1.1x less likely). Before this race he had 1 wins and 4 podiums in 6 races at Suzuka Circuit. These are the inputs the model relies on; a large contribution is not proof of what decides a podium.
- fidelity recall@3 = 1.0, causal flags = none
- SHAP plot: `e02_shap.png`

## e03: Leclerc, 2024 Monaco GP from pole: podium predicted

- **Charles Leclerc**, 2024 Monaco Grand Prix (Ferrari) | probability **77%** -> PODIUM (threshold 30%) | actual finish P1
- pushes up: quali_pos (+18 pts), grid_rel (+18 pts), grid (+18 pts)
- pushes down: team_podiums_last5 (-4 pts), team_mech_rate_last10 (-1 pts), no_quali_time (-1 pts)
- LIME local model 0.25 vs real 0.77
- facts: fact_driver_at_circuit; fact_driver_season_so_far; fact_constructor_recent_reliability
- explanation (fallback (no model configured)): The model gives Charles Leclerc a 77% chance of a podium in the 2024 Monaco Grand Prix, so it predicts a podium (threshold 30%). It leans towards a podium mostly on qualifying position (1, about +18 points), grid position relative to the field (0.05, about +18 points) and grid position (1, about +18 points). Pulling the other way: team podiums in the last 5 races (5, about -4 points). Before this race he had 0 wins and 0 podiums in 5 races at Circuit de Monaco. These are the inputs the model relies on; a large contribution is not proof of what decides a podium.
- fidelity recall@3 = 1.0, causal flags = none
- SHAP plot: `e03_shap.png`

## e04: Albon, 2024 Canadian GP from P10 in a Williams: clear non-podium

- **Alexander Albon**, 2024 Canadian Grand Prix (Williams) | probability **1%** -> NO PODIUM (threshold 30%) | actual finish P17
- pushes up: quali_pos (+0 pts), grid (+0 pts), team_podiums_last5 (+0 pts)
- pushes down: team_best_finish_last5 (-1 pts), drv_podium_rate_last5 (-0 pts), con_pts_share (-0 pts)
- LIME local model 0.01 vs real 0.01
- facts: fact_driver_at_circuit; fact_driver_season_so_far; fact_constructor_recent_reliability
- explanation (fallback (no model configured)): The model gives Alexander Albon a 1% chance of a podium in the 2024 Canadian Grand Prix, so it predicts no podium (threshold 30%). It leans towards a podium mostly on qualifying position (10, about 1.1x more likely). Pulling the other way: team's recent best finishes (14.60, about -1 points), recent podium rate (last 5 races) (0.00, about 1.2x less likely) and team points vs the leading team (0.01, about 1.2x less likely). Before this race he had 0 wins and 0 podiums in 3 races at Circuit Gilles Villeneuve. These are the inputs the model relies on; a large contribution is not proof of what decides a podium.
- fidelity recall@3 = 1.0, causal flags = none
- SHAP plot: `e04_shap.png`

## e05: Verstappen, 2021 Qatar GP: qualified 2nd, started 7th after a penalty (the Milestone 1 local-explanation case)

- **Max Verstappen**, 2021 Qatar Grand Prix (Red Bull) | probability **72%** -> PODIUM (threshold 30%) | actual finish P2
- pushes up: drv_podium_rate_last5 (+26 pts), team_best_finish_last5 (+22 pts), quali_pos (+18 pts)
- pushes down: team_podiums_last5 (-7 pts), con_wins_before (-1 pts), front_row (-1 pts)
- LIME local model 0.17 vs real 0.72
- facts: fact_driver_season_so_far; fact_constructor_recent_reliability
- explanation (fallback (no model configured)): The model gives Max Verstappen a 72% chance of a podium in the 2021 Qatar Grand Prix, so it predicts a podium (threshold 30%). It leans towards a podium mostly on recent podium rate (last 5 races) (1.00, about +26 points), team's recent best finishes (1.60, about +22 points) and qualifying position (2, about +18 points). Pulling the other way: team podiums in the last 5 races (8, about -7 points). These are the inputs the model relies on; a large contribution is not proof of what decides a podium.
- fidelity recall@3 = 1.0, causal flags = none
- SHAP plot: `e05_shap.png`

## e06: Same Norris row, but the user says he starts P10: the chat value overrides the data

- **Lando Norris**, 2024 Miami Grand Prix (McLaren) | probability **19%** -> NO PODIUM (threshold 30%) | actual finish P1
- pushes up: team_best_finish_last5 (+8 pts), quali_pos (+7 pts), drv_podium_rate_last5 (+5 pts)
- pushes down: front_row (-1 pts), no_quali_time (-1 pts), team_podiums_last5 (-1 pts)
- LIME local model 0.17 vs real 0.19
- facts: fact_driver_at_circuit; fact_driver_season_so_far; fact_constructor_recent_reliability
- explanation (fallback (no model configured)): The model gives Lando Norris a 19% chance of a podium in the 2024 Miami Grand Prix, so it predicts no podium (threshold 30%). It leans towards a podium mostly on team's recent best finishes (4, about +8 points), qualifying position (5, about +7 points) and recent podium rate (last 5 races) (0.40, about +5 points). Before this race he had 0 wins and 0 podiums in 2 races at Miami International Autodrome. These are the inputs the model relies on; a large contribution is not proof of what decides a podium.
- fidelity recall@3 = 1.0, causal flags = none
- SHAP plot: `e06_shap.png`

## e07: Manual input: a debutant starting 15th in a midfield car (form features are unknown and filled by the model)

- **manual input**, - (-) | probability **0%** -> NO PODIUM (threshold 30%)
- pushes up: team_podiums_last5 (+0 pts), field_size (+0 pts), gap_to_pole_pct (+0 pts)
- pushes down: team_best_finish_last5 (-0 pts), grid_rel (-0 pts), quali_pos (-0 pts)
- LIME local model -0.03 vs real 0.00
- facts: none
- explanation (fallback (no model configured)): The model gives this driver a less than 1% chance of a podium, so it predicts no podium (threshold 30%). Pulling the other way: team's recent best finishes (12, about 1.6x less likely), grid position relative to the field (0.75, about 1.5x less likely) and qualifying position (15, about 1.4x less likely). These are the inputs the model relies on; a large contribution is not proof of what decides a podium.
- fidelity recall@3 = 1.0, causal flags = none
- SHAP plot: `e07_shap.png`
