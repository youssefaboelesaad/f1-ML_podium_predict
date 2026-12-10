"""Automatic metrics for the grounded answers (Section 6: LLM comparison).

The gold facts are the rows the template returned at evaluation time (the same rows the model saw),
never hand-written numbers.

  correctness    every KEY fact of the rows appears in the answer.  Key facts = the names in the first
                 rows (driver / team / circuit ...) + the numeric columns the question asks about
                 ("wins" -> Wins, "pole" -> Starts_From_Pole ...).  Numbers may be written with fewer
                 decimals, as a percentage of a rate, or as a word ("nine").
  faithfulness   the answer adds no number and no driver/team name that is not in the context
                 (rows shown to the model, the question, the entities and the scope line).
  refusal        on probe questions the graph cannot answer, the answer says the data does not cover it
                 and invents no number.
  scope          the answer says what the figures cover (heuristic, reported as a secondary metric).
  causal         causal wording (reuses f1_predict.explain.causal_flags).

These are heuristics: every flagged answer is listed in llm_failures.md so it can be checked by hand.
"""
from __future__ import annotations

import json
import re
import unicodedata

from f1_predict.explain import causal_flags  # noqa: F401  (re-exported for the scripts)

from .prompts import MAX_ROWS

WORDS = {"zero": 0, "no": 0, "one": 1, "once": 1, "two": 2, "twice": 2, "three": 3, "four": 4, "five": 5, "six": 6,
         "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
         "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
         "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}

# question words -> result columns they ask for (substring match on the column name, lower case)
ASKS = [
    (r"\b(wins?|victor\w*|winners?)\b|\bwon\b(?!.*\bpoints?\b)", ["wins", "ahead"]),
    (r"\bpodium", ["podium"]),
    (r"\bpoints?\b", ["points"]),
    (r"\bpole", ["starts_from_pole", "qualifying_p1"]),
    (r"\bhow many (grands? prix|races) (did|has|have)\b(?!.*\b(win|won)\b)|\b(race )?starts\b(?! from)|\bentries\b",
     ["=races", "=race_starts", "=race_entries"]),
    (r"\baverage|\bavg\b|on average", ["avg"]),
    (r"\b(reliab|dependab|classified|finish rate)", ["reliability"]),
    (r"\b(mechanical|failure|fail|retire|dnf)", ["=car_failures", "=failures", "=retirements"]),
    (r"\b(climb|gain|places|positions)", ["places_gained"]),
    (r"\b(ahead|outqualif|beat|head to head|vs|versus|more often|on top)", ["ahead"]),
    (r"\bhow many (pit )?stops|\bhow many times .*\bpit|\bnumber of (pit )?stops", ["=stops", "#rows"]),
    (r"\b(fastest|quickest|slowest|longest)\b(?!.*\baverage)", ["=seconds", "=duration"]),
    (r"\b(rounds|calendar)\b", ["=races"]),
    (r"\bnationality\b", ["nationality"]),
    (r"\b(country|where)\b", ["country"]),
    (r"\b(debut|first race)\b", ["first_race", "first_season"]),
    (r"\bteams?\b.*\b(race|drive|drove)\b|\bdrove for\b|\braced for\b", ["constructors"]),
]
NAME_COLS = re.compile(r"^(driver(_\d)?|constructor|from_constructor|to_constructor|winner)$", re.I)
TEAM_WORDS = re.compile(r"\b(teams?|constructors?|cars?|for whom|line-?up)\b|\b(switch|chang|moved)", re.I)
SINGULAR = re.compile(r"^\s*(\w+ )?(who (won|was|has|had|climbed|gained|topped|set|took)|which (driver|team|constructor) |"
                      r"what was the (fastest|quickest|slowest|longest))(?!.*\b(were|top|podium|list|all)\b)", re.I)
NOT_FACT_COLS = re.compile(r"(latitude|longitude|code|permanent_number|date|round|race$|location|q1|q2|q3)", re.I)

REFUSAL = re.compile(r"(does(n't| not) (include|contain|cover|have|record|list|hold|store|track|provide|show|say)|"
                     r"(do|does|did)n't (have|include|contain|record|track)|"
                     r"not (available|recorded|tracked|in the (data|knowledge graph|results))|no (data|information|record)s? (on|about|for)|"
                     r"insufficient|can(no|')t (tell|say|answer|find|provide|give|determine)|unable to|"
                     r"isn't (available|recorded|tracked|part of)|"
                     # the model ignored the context altogether
                     r"(don't|do not|didn't) (see|receive|have) (a|any|the)? ?(specific )?question|what('s| is) your question|"
                     r"let me know what you('d)? like|ready to (help|answer))", re.I)
# NB: "sprint races are not included" is a scope statement, not a refusal, so "not included" alone is not matched.
SCOPE = re.compile(r"(\bonly\b|exclud|not includ|sprint|\bcover|from the (knowledge graph|data|results)|"
                   r"in the (data|graph|knowledge graph)|according to|based on|as recorded|grand prix (races|results) only|"
                   r"top \d|first \d|shown)", re.I)


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s))
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def numbers_in(text: str) -> list[float]:
    t = str(text).replace(",", "")
    nums = [float(x) for x in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?", t)]
    nums += [float(x) for x in re.findall(r"\bP(\d+)\b", t)]
    return nums


def word_numbers(text: str) -> list[float]:
    return [float(WORDS[w]) for w in re.findall(r"[a-z]+", norm(text)) if w in WORDS]


def _num(v):
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str) and re.fullmatch(r"-?\d+(\.\d+)?", v.strip()):
        return float(v)
    return None


def variants(x: float) -> set:
    out = {x, round(x, 1), round(x, 2), float(round(x))}
    if 0 < abs(x) <= 1:                                     # a rate may be written as a percentage
        out |= {round(x * 100, 1), float(round(x * 100)), round(x * 100, 2)}
    return out


def _has_number(answer_nums: list, x: float) -> bool:
    vs = variants(x)
    return any(abs(a - v) < 1e-6 for a in answer_nums for v in vs)


def _has_name(answer: str, value: str) -> bool:
    a, v = norm(answer), norm(value)
    if v in a:
        return True
    words = [w for w in re.findall(r"[a-z]+", v)]
    return len(words) >= 2 and len(words[-1]) >= 4 and re.search(rf"\b{re.escape(words[-1])}\b", a) is not None


# ------------------------------------------------------------------ key facts and correctness
def _wanted(cols: list, frags: list) -> set:
    out = set()
    for f in frags:
        if f == "#rows":
            out.add("#rows")
            continue
        out |= {c for c in cols if (c.lower() == f[1:] if f.startswith("=") else f in c.lower())}
    return out


def key_facts(question: str, columns: list, rows: list, max_rows: int = 3) -> list[dict]:
    """The facts a correct answer must contain.  For a follow-up pass "previous question + this one".

    * names: the name columns of the first rows (one row for a singular question: "who won", "which team");
      team columns only when the question is about teams or the rows have no driver column.
    * numbers: the columns the question's wording asks for, from the FIRST row only (a ranking answer
      must give the leader's figure; reading out every row is not required).
    """
    if not rows:
        return []
    cols = columns or list(rows[0].keys())
    q = norm(question)
    wanted = set()
    for pat, frags in ASKS:
        if re.search(pat, q):
            wanted |= _wanted(cols, frags)
    n_rows = 1 if (len(rows) == 1 or SINGULAR.search(q)) else min(max_rows, len(rows))
    has_driver = any(re.match(r"^driver(_\d)?$", c, re.I) for c in cols)
    teams_ok = bool(TEAM_WORDS.search(q)) or not has_driver
    facts, count_done = [], False
    if "#rows" in wanted:                                   # "how many stops": the answer is the row count
        wanted.discard("#rows")
        if not any(c.lower() == "stops" for c in cols):
            facts.append({"col": "(rows)", "kind": "number", "value": float(len(rows))})
            count_done = True
    for i, r in enumerate(rows[:n_rows]):
        for c in cols:
            v = r.get(c)
            if v is None or NOT_FACT_COLS.search(c):
                continue
            if NAME_COLS.match(c) and isinstance(v, str):
                if "constructor" in c.lower() and not teams_ok:
                    continue
                facts.append({"col": c, "kind": "name", "value": v})
            elif c in wanted and (i == 0 or len(rows) <= 2):
                x = _num(v)
                if x is not None:
                    facts.append({"col": c, "kind": "number", "value": x})
                elif isinstance(v, str) and len(v) <= 40:
                    facts.append({"col": c, "kind": "name", "value": v})
                elif isinstance(v, list) and v and len(v) <= 6:
                    facts += [{"col": c, "kind": "name", "value": str(x_)} for x_ in v]
    if len(rows) == 1 and not wanted and not count_done:
        for c in cols:                                       # nothing matched the wording: the first count
            x = _num(rows[0].get(c))
            if x is not None and not NOT_FACT_COLS.search(c) and not re.search(r"season|year", c, re.I):
                facts.append({"col": c, "kind": "number", "value": x})
                break
    seen, out = set(), []
    for f in facts:
        k = (f["kind"], str(f["value"]))
        if k not in seen:
            seen.add(k)
            out.append(f)
    return out


def correctness(answer: str, question: str, columns: list, rows: list) -> dict:
    facts = key_facts(question, columns, rows)
    nums = numbers_in(answer) + word_numbers(answer)
    missing = [f for f in facts if not (_has_number(nums, f["value"]) if f["kind"] == "number" else _has_name(answer, f["value"]))]
    return {"correct": bool(facts) and not missing, "n_facts": len(facts), "missing": missing,
            "facts": facts}


# ------------------------------------------------------------------ faithfulness
def allowed_numbers(rows: list, question: str, extra_text: str = "", max_rows: int = MAX_ROWS) -> set:
    vals = set(numbers_in(question)) | set(numbers_in(extra_text))
    shown = rows[:max_rows]
    vals |= {float(len(rows)), float(len(shown))}
    for r in shown:
        for v in r.values():
            for x in (v if isinstance(v, list) else [v]):
                n = _num(x)
                if n is not None:
                    vals |= variants(n)
                elif isinstance(x, str):
                    for y in numbers_in(x):
                        vals |= variants(y)
    return vals


def unsupported(answer: str, rows: list, question: str, extra_text: str = "", known_names=()) -> dict:
    ok = allowed_numbers(rows, question, extra_text)
    extra_nums = sorted({x for x in numbers_in(answer)
                         if not any(abs(x - v) < 1e-6 for v in ok) and not (1 <= x <= 3 and float(x).is_integer())})
    ctx = norm(json.dumps(rows[:MAX_ROWS], ensure_ascii=False) + " " + question + " " + extra_text)
    a = norm(answer)
    extra_names = sorted({n for n in known_names if len(n) >= 5 and re.search(rf"\b{re.escape(norm(n))}\b", a)
                          and norm(n) not in ctx})
    return {"faithful": not extra_nums and not extra_names, "extra_numbers": extra_nums, "extra_names": extra_names}


def refused(answer: str) -> bool:
    """Says the data cannot answer.  Scope statements about sprints are ignored."""
    a = (answer or "").replace("\u2019", "'").replace("\u2018", "'")
    a = re.sub(r"sprint[^.]*\.", "", a, flags=re.I)
    return bool(REFUSAL.search(a))


def scope_mentioned(answer: str) -> bool:
    return bool(SCOPE.search(answer or ""))
