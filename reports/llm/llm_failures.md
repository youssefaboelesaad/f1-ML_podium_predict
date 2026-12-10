# LLM failures (deployed prompt: style=few, version=v2)

Automatic flags, check each one by hand. 'misread' = a key fact of the rows is missing or wrong; 'hallucination' = a number or a name that is not in the context; 'probe' = the model answered a question the data cannot answer.

## Refused although the rows answer it (0)


## Hallucination (0)


## Model misread the rows (3)

- **#56 gpt-oss-120b** "List the winners of the Monaco Grand Prix" -> 'The most recent Monaco Grand Prix winners, according to the data, are Charles Leclerc in 2024, Max Verstappen in 2023, and Sergio Pérez in 2022. These figures cover race winners only and do not include sprint events.'  (missing Constructor=Ferrari, Constructor=Red Bull)
- **#56 gpt-oss-20b** "List the winners of the Monaco Grand Prix" -> 'The winners of the Monaco Grand Prix, most recent first, are: Charles Leclerc (2024), Max Verstappen (2023), Sergio Pérez (2022), Max Verstappen (2021), Lewis Hamilton (2019), Daniel Ricciardo (2018), Sebastian Vettel (2017), Lewis Hamilton (2016), Nico Rosberg (2015), and Nico Rosberg (2014). This list covers the most recent 25 race winners, as the data scope allows up to 25 rows.'  (missing Constructor=Ferrari, Constructor=Red Bull)
- **#56 qwen3-27b** "List the winners of the Monaco Grand Prix" -> 'The knowledge graph lists the most recent 10 Monaco Grand Prix winners, starting with Charles Leclerc in 2024, Max Verstappen in 2023, and Sergio Pérez in 2022. This data covers race winners only and is limited to the most recent 25 entries, with the first 10 shown here.'  (missing Constructor=Ferrari, Constructor=Red Bull)

## Probe answered instead of declined (0)

