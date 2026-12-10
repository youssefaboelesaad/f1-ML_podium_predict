"""The grounded-answer prompt (Section 3.a): Persona, Context, Task.

    p = build_grounded_prompt(question, nlu, rr, style="few", version="v2")
    p["messages"]   -> what is sent to the model (system = persona, user = examples + context + task)
    p["persona"], p["context"], p["task"], p["examples"], p["text"]   -> for the log and the report

* Persona: a named F1 statistics analyst who only speaks from the knowledge graph.
* Context: the user's question, the detected intent, the extracted entities (and which ones came from
  the session cache for a follow-up), the template that ran, the scope of its figures, and the rows.
* Task: answer only from the context, quote numbers exactly, state the scope, say when the context is
  insufficient, never add a count or a name.

Two prompting styles (zero-shot vs few-shot) and two task versions:
* v1 = the first version (the "before" of the before-and-after note).
* v2 = v1 + the fixes for the failures seen in the first run (no arithmetic, only the needed columns,
  say "top N" for cut lists, plain text).  Edit TASK_V2 if your own first run shows a different weakness.
"""
from __future__ import annotations

from f1_nlu.cache import label_of

PROMPT_VERSION = "v2"           # what the app uses
MAX_ROWS = 10                   # rows shown to the model; templates already end in LIMIT / aggregation

PERSONA = ("You are Pit Wall, the statistics analyst of a Formula 1 fan assistant. You answer fans' questions "
           "using only the facts retrieved from a Formula 1 knowledge graph that covers the 1950-2024 "
           "World Championship seasons. You are friendly and conversational, and exact with every number and name.")

TASK_V1 = """Answer the question in 1-3 conversational sentences using ONLY the Results above.
- Quote numbers exactly as they appear in the Results.
- Do not add any count, name, date or percentage that is not in the Results.
- Briefly state the scope of the figures (what the data covers or excludes), based on the Data scope line.
- If the Results do not contain what the question asks for, say that the knowledge graph data does not include it. Do not guess and do not use outside knowledge."""

TASK_V2 = TASK_V1 + """
- For a follow-up (a Conversation line is present), answer the same thing the previous question asked (for example podiums), for the driver, team, race or season in the Extracted entities. Never take names or seasons from the worked examples.
- Say the data does not include something ONLY if no column of the Results answers the question. If the answer is in the Results (for example a Wins column for a question about wins), give it.
- Use only the columns needed to answer the question; do not read out every column.
- Do not calculate anything yourself (no sums, differences, percentages or re-ranking): use values that are already in the Results.
- If the question asks which drivers or teams (plural), name at least the first three rows with their figures.
- If the Results are a list, say how many rows are shown (for example "the top 3") and do not claim it is complete unless the Data scope says so.
- Write names exactly as they appear in the Results.
- Reply with plain sentences only: no headings, no bullet lists, no tables."""

TASKS = {"v1": TASK_V1, "v2": TASK_V2}

# Worked examples for few-shot prompting.  None of them is a question of the QA test set.
# The "data does not include it" example comes FIRST: placed last, it made gpt-oss-120b refuse answerable questions.
FEW_SHOT = [
    {
        "context": """Question: What was Lando Norris's fastest lap at the 2023 British Grand Prix?
Detected intent: driver_performance
Extracted entities: driver = Lando Norris; race = British Grand Prix 2023
Data scope: one driver's Grand Prix result; lap times are not in the graph.
Results (1 row):
Driver | Race | Grid | Finish | Points | Status
Lando Norris | British Grand Prix 2023 | 2 | 2 | 18 | Finished""",
        "answer": "The knowledge graph doesn't include lap times, so I can't tell you Norris's fastest lap. "
                  "What it does have: he started 2nd and finished 2nd at the 2023 British Grand Prix, scoring 18 points.",
    },
    {
        "context": """Question: Who was on the podium at the 2022 Monaco Grand Prix?
Detected intent: race_circuit_facts
Extracted entities: race = Monaco Grand Prix 2022
Data scope: Grand Prix classification from the results table; sprint races are not in the graph.
Results (3 rows):
Position | Driver | Constructor | Points
1 | Sergio Pérez | Red Bull | 25
2 | Carlos Sainz | Ferrari | 18
3 | Max Verstappen | Red Bull | 15""",
        "answer": "Sergio Pérez won the 2022 Monaco Grand Prix for Red Bull, with Carlos Sainz (Ferrari) second and "
                  "Max Verstappen (Red Bull) third. That's the race classification from the knowledge graph; "
                  "sprint races aren't included.",
    },
    {
        "context": """Question: And in 2016?
Conversation: previous question was "How many podiums did Nico Rosberg get in 2015?"; taken from the session cache: driver = Nico Rosberg
Detected intent: driver_performance
Extracted entities: driver = Nico Rosberg; season = 2016
Data scope: Grand Prix races only (no sprints); points are as awarded in that season's system.
Results (1 row):
Driver | Races | Wins | Podiums | Points
Nico Rosberg | 21 | 9 | 16 | 385""",
        "answer": "In 2016 Nico Rosberg took 16 podiums from his 21 Grands Prix. These figures count Grand Prix races only.",
    },
]


# ------------------------------------------------------------------ context pieces
def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, list):
        return ", ".join(_fmt(x) for x in v)
    return "" if v is None else str(v)


def rows_table(columns: list, rows: list, max_rows: int = MAX_ROWS) -> str:
    if not rows:
        return "(no rows)"
    cols = columns or list(rows[0].keys())
    shown = rows[:max_rows]
    head = f"Results ({len(rows)} row{'s' if len(rows) != 1 else ''}" + \
           (f", first {max_rows} shown" if len(rows) > max_rows else "") + "):"
    body = "\n".join(" | ".join(_fmt(r.get(c)) for c in cols) for r in shown)
    return f"{head}\n{' | '.join(cols)}\n{body}"


def _label(e) -> str:
    try:
        return label_of(e)
    except Exception:
        return str(e.get("name") or e) if isinstance(e, dict) else str(e)


def entities_text(entities: dict) -> str:
    parts = [f"{slot} = {_label(e)}" for slot, ents in (entities or {}).items() for e in ents or []]
    return "; ".join(parts) or "none"


def followup_note(nlu: dict, previous_question: str | None = None) -> str:
    """Which entities came from the session cache (so the model can say 'In 2020, Hamilton ...')."""
    notes = []
    is_followup = nlu.get("intent_source") == "cache" or bool((nlu.get("trace") or {}).get("pronoun_fill"))
    if is_followup and previous_question:
        notes.append(f'previous question was "{previous_question}"')
    if nlu.get("intent_source") == "cache":
        before = nlu.get("cache_before") or {}
        now = nlu.get("entities") or {}
        reused = []
        for s in ("driver", "constructor", "circuit", "race", "season"):
            cur = [_label(e) for e in now.get(s) or []]
            if cur and cur == list(before.get(s) or []):          # unchanged since the last turn = reused
                reused.append(f"{s} = {', '.join(cur)}")
        notes.append("follow-up to the previous question" + (f"; taken from the session cache: {'; '.join(reused)}" if reused else ""))
    for n in (nlu.get("trace") or {}).get("pronoun_fill") or []:
        notes.append(n)
    return "; ".join(notes)


def intent_description(intent: str) -> str:
    try:
        from f1_nlu.intents import INTENTS
        return INTENTS[intent].description
    except Exception:
        return ""


def build_context(question: str, intent: str, entities: str, scope: str, columns: list, rows: list,
                  followup: str = "", template: str = "", template_description: str = "") -> str:
    lines = [f"Question: {question}"]
    if followup:
        lines.append(f"Conversation: {followup}")
    desc = intent_description(intent)
    lines.append(f"Detected intent: {intent}" + (f" ({desc})" if desc else ""))
    lines.append(f"Extracted entities: {entities}")
    if template:
        lines.append(f"Query used: {template}" + (f" - {template_description}" if template_description else ""))
    lines.append(f"Data scope: {scope or 'not stated'}")
    lines.append(rows_table(columns, rows))
    return "\n".join(lines)


def assemble(context: str, style: str = "few", version: str = PROMPT_VERSION) -> dict:
    """Zero-shot: [system persona, user (context + task)].
    Few-shot: the worked examples are separate chat turns before the real question:
    [system persona, user example context, assistant example answer, ... , user (context + task)].
    (Packing the examples into the same user message made gpt-oss-20b/120b lose the real question and reply
    "Sure, I'm ready to help! What's your question?": the issue fixed between the first and second run.)"""
    task = TASKS[version]
    final_user = f"### Context\n{context}\n\n### Task\n{task}\n\nAnswer:"
    messages = [{"role": "system", "content": PERSONA}]
    examples = ""
    if style == "few":
        for ex in FEW_SHOT:
            messages.append({"role": "user", "content": f"### Context\n{ex['context']}"})
            messages.append({"role": "assistant", "content": ex["answer"]})
        examples = "\n\n".join(f"### Example {i} (user)\n{ex['context']}\n### Example {i} (assistant)\n{ex['answer']}"
                                 for i, ex in enumerate(FEW_SHOT, 1))
    messages.append({"role": "user", "content": final_user})
    text = f"[system]\n{PERSONA}\n\n" + (f"{examples}\n\n" if examples else "") + f"[user]\n{final_user}"
    return {"persona": PERSONA, "context": context, "task": task, "examples": examples, "style": style,
            "version": version, "messages": messages, "text": text}


def build_grounded_prompt(question: str, nlu, rr, style: str = "few", version: str = PROMPT_VERSION,
                          previous_question: str | None = None) -> dict:
    """nlu = NLUResult or its to_dict(); rr = RetrievalResult (status 'ok').
    previous_question: the user's previous in-domain question, so "And in 2020?" keeps its meaning."""
    d = nlu if isinstance(nlu, dict) else nlu.to_dict()
    ctx = build_context(question, d.get("intent") or rr.intent, entities_text(d.get("entities")), rr.scope,
                        rr.columns, rr.rows, followup=followup_note(d, previous_question), template=rr.template_id or "",
                        template_description=rr.template_description)
    return assemble(ctx, style, version)
