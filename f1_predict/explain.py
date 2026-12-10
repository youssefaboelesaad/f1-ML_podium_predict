"""Prediction explanation (Section 4.c).

The explanation prompt receives: the feature values, the strongest positive and negative LOCAL
contributions (live SHAP), the GLOBAL SHAP findings of Milestone 1, and pre-race facts retrieved
from the knowledge graph with the fact_* Cypher templates, restricted to races strictly before
the scored race.  The language model only turns these facts into sentences.

    facts  = pre_race_facts(retriever, pred.context)            # list of RetrievalResult (may be empty)
    prompt = build_prompt(pred, facts, artifact["global_shap"])  # {"persona","context","task","text"}
    text   = explain(pred, facts, artifact["global_shap"], llm_fn)   # llm_fn(prompt_text) -> str; Member 3

If llm_fn is missing or raises, the result says "API connection error" and falls back to
fallback_explanation(), a template that reads the same numbers without a model.
"""
from __future__ import annotations

import re

from .spec import FRIENDLY

PERSONA = ("You are a Formula 1 data analyst who explains a statistical model's podium prediction to an ordinary "
           "fan. You are friendly and precise, and you never claim more than the numbers show.")

TASK = """Write 4-6 short sentences for a non-technical F1 fan:
1. Start with the prediction: the podium probability (as a percentage) and the predicted class, and say the threshold.
2. Name the features that pushed the probability UP and those that pushed it DOWN, using the plain names given, and say roughly by how much (use the 'about +N points' or 'about Nx more/less likely' figures exactly as given).
3. Optionally add one supporting fact from 'Knowledge-graph facts' if it is relevant, and say it is from races before this one.
Rules:
- Describe what the MODEL RELIES ON. Never say a feature caused, led to or will produce a podium (no "because", "due to", "causes", "leads to", "thanks to").
- Use only the numbers, features and facts in the context. Do not invent a feature, a value or a fact.
- If a value was filled in by the model (marked 'filled with the training median'), say it was unknown.
- Do not mention log-odds or SHAP by name; say "the model's reasoning"."""

CAUSAL = re.compile(r"(?<!not )(?<!no )\b(because( of)?|due to|caus(e|es|ed|ing)|leads? to|led to|result(s|ed)? in|thanks to|"
                    r"responsible for|guarantee[sd]?|ensures?|will (finish|make|reach|get)|makes? (him|her|them) (finish|win))\b", re.I)


def pre_race_facts(retriever, ctx: dict) -> list:
    """Cypher facts dated strictly before the race (Section 4.c). Empty list if the race is not in the data."""
    if not retriever or not ctx.get("date") or not ctx.get("driver_id"):
        return []
    p = {"driver_id": ctx["driver_id"], "circuit_id": ctx.get("circuit_id"), "constructor_id": ctx.get("constructor_id"),
         "year": ctx.get("year"), "cutoff_date": ctx["date"]}
    out = []
    for tid in ("fact_driver_at_circuit", "fact_driver_season_so_far", "fact_constructor_recent_reliability"):
        rr = retriever.run_template(tid, dict(p), reason="pre-race fact for the explanation")
        if rr.status == "ok":
            out.append(rr)
    return out


def _fmt_value(c) -> str:
    v = c["value"]
    if v is None:
        return f"unknown (filled with the training median {c['value_used']:.2f})"
    if c["feature"] in ("front_row", "pit_lane_start", "has_quali", "no_quali_time"):
        return "yes" if v >= 0.5 else "no"
    if c["feature"] in ("drv_podium_rate_last5", "drv_pts_share", "con_pts_share", "team_mech_rate_last10", "grid_rel"):
        return f"{v:.2f}"
    return f"{v:g}" if float(v).is_integer() else f"{v:.2f}"


def pct(p: float) -> str:
    return "less than 1%" if p < 0.005 else f"{p:.0%}"


def effect_text(c) -> str:
    """'about +12 points' when the probability moves visibly, otherwise an odds multiplier ('about 3.1x less likely')."""
    import math
    if abs(c["pp"]) >= 1:
        return f"about {'+' if c['shap'] > 0 else '-'}{abs(c['pp']):.0f} points"
    factor = math.exp(abs(c["shap"]))
    return f"about {factor:.1f}x {'more' if c['shap'] > 0 else 'less'} likely"


def build_prompt(pred, facts: list, global_shap: dict, k: int = 3) -> dict:
    ctx = pred.context or {}
    who = ctx.get("driver", "the driver")
    race = ctx.get("race", "this race")
    feats = "\n".join(f"- {c['label']}: {_fmt_value(c)}" for c in sorted(pred.contributions, key=lambda c: c['feature']))
    up = "\n".join(f"- {c['label']} ({_fmt_value(c)}): {effect_text(c)}" for c in pred.top(+1, k)) or "- none"
    down = "\n".join(f"- {c['label']} ({_fmt_value(c)}): {effect_text(c)}" for c in pred.top(-1, k)) or "- none"
    g = sorted(global_shap.items(), key=lambda kv: kv[1]["mean_abs"], reverse=True)[:5]
    glob = "\n".join(f"- {FRIENDLY[f]} (on average the model's {i + 1}{'st' if i == 0 else 'nd' if i == 1 else 'rd' if i == 2 else 'th'} "
                     f"most-used input; higher values push the probability {'up' if v['direction'] > 0 else 'down'})"
                     for i, (f, v) in enumerate(g))
    fact_lines = []
    for rr in facts:
        for r in rr.rows[:1]:
            fact_lines.append("- " + "; ".join(f"{k_.replace('_', ' ')}: {v}" for k_, v in r.items() if v is not None)
                              + f"  [{rr.scope}]")
    facts_txt = "\n".join(fact_lines) or "- none available (the race is not in the knowledge graph)"
    actual = ""
    if "actual_finish" in ctx:
        actual = f"\nActual result (for display only, NOT known before the race): finished P{ctx['actual_finish']}."
    context = f"""Driver and race: {who}, {race}{f" ({ctx['constructor']})" if ctx.get('constructor') else ''}
Prediction: podium probability {pct(pred.probability)}; predicted class: {'PODIUM' if pred.predicted_podium else 'NO PODIUM'} (threshold {pred.threshold:.0%}).

Pre-race feature values:
{feats}

Strongest contributions for THIS prediction (pushing UP):
{up}
Strongest contributions for THIS prediction (pushing DOWN):
{down}

What the model relies on in general (Milestone 1 SHAP on 2020-2021 races):
{glob}

Knowledge-graph facts (races strictly before this race):
{facts_txt}{actual}"""
    text = f"{PERSONA}\n\n### Context\n{context}\n\n### Task\n{TASK}"
    return {"persona": PERSONA, "context": context, "task": TASK, "text": text}


def fallback_explanation(pred, facts: list | None = None, k: int = 3) -> str:
    """No-LLM explanation from the same numbers (used on 'API connection error')."""
    ctx = pred.context or {}
    who = ctx.get("driver", "this driver")
    s = [f"The model gives {who} a {pct(pred.probability)} chance of a podium"
         + (f" in the {ctx['race']}" if ctx.get("race") else "")
         + f", so it predicts {'a podium' if pred.predicted_podium else 'no podium'} (threshold {pred.threshold:.0%})."]
    up = [c for c in pred.top(+1, k) if abs(c["shap"]) >= 0.1]
    down = [c for c in pred.top(-1, k) if abs(c["shap"]) >= 0.1]
    if not up and not down:
        s.append("No single input moves the prediction much.")
    if up:
        s.append("It leans towards a podium mostly on " + _join([f"{c['label']} ({_fmt_value(c)}, {effect_text(c)})" for c in up]) + ".")
    if down:
        s.append("Pulling the other way: " + _join([f"{c['label']} ({_fmt_value(c)}, {effect_text(c)})" for c in down]) + ".")
    for rr in (facts or [])[:1]:
        r = rr.rows[0]
        if "Races_Here" in r:
            s.append(f"Before this race he had {r['Wins_Here']} wins and {r['Podiums_Here']} podiums in {r['Races_Here']} races at {r['Circuit']}.")
    s.append("These are the inputs the model relies on; a large contribution is not proof of what decides a podium.")
    return " ".join(s)


def _join(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def explain(pred, facts, global_shap, llm_fn=None) -> dict:
    prompt = build_prompt(pred, facts, global_shap)
    if llm_fn is None:
        return {"text": fallback_explanation(pred, facts), "source": "fallback (no model configured)",
                "error": None, "prompt": prompt}
    try:
        return {"text": llm_fn(prompt["text"]), "source": "llm", "error": None, "prompt": prompt}
    except Exception as e:                                       # the UI shows only this message
        return {"text": fallback_explanation(pred, facts), "source": "fallback", "error": "API connection error",
                "detail": f"{type(e).__name__}: {e}", "prompt": prompt}


# ------------------------------------------------------------------ evaluation helpers (explanation fidelity, causal language)
ALIASES = {
    "grid": ["grid position", "grid slot", "starting position", "starts from", "starting from", "grid"],
    "grid_rel": ["relative grid", "grid position relative", "relative to the field"],
    "front_row": ["front row"], "pit_lane_start": ["pit lane", "pit-lane"], "field_size": ["number of cars", "field size"],
    "quali_pos": ["qualifying position", "qualified", "qualifying"], "gap_to_pole_pct": ["gap to pole", "off pole", "pole time"],
    "grid_minus_quali": ["penalty", "grid vs qualifying", "grid versus qualifying"],
    "has_quali": ["qualifying result"], "no_quali_time": ["no qualifying lap", "no lap time"],
    "drv_podium_rate_last5": ["podium rate", "recent podiums", "last five races", "last 5 races", "recent form"],
    "drv_avg_finish_last5": ["average finish", "recent finishes", "finishing average"],
    "drv_races_before": ["experience", "races before", "career races"],
    "team_podiums_last5": ["team podiums", "team's podiums"],
    "team_best_finish_last5": ["team's recent best", "team best finish", "team's best finishes", "best finishes"],
    "team_mech_rate_last10": ["failure rate", "reliability", "car-failure", "car failure"],
    "drv_pts_share": ["championship points", "points vs the leader", "points share", "standings"],
    "drv_wins_before": ["wins so far", "wins this season", "season wins"],
    "con_pts_share": ["team points", "constructors' points", "leading team"],
    "con_wins_before": ["team wins"],
}


def mentioned_features(text: str) -> set:
    low = text.lower()
    return {f for f, words in ALIASES.items() if any(w in low for w in words)}


def explanation_fidelity(text: str, pred, k: int = 3) -> dict:
    """Share of the top-k local contributions (by |SHAP|) that the explanation names, and features it names that are not in the top 6."""
    top = [c["feature"] for c in pred.contributions[:k]]
    allowed = {c["feature"] for c in pred.contributions[:6]}
    said = mentioned_features(text)
    hit = [f for f in top if f in said]
    return {"top_k": top, "mentioned": sorted(said), "recall_at_k": round(len(hit) / max(1, len(top)), 3),
            "outside_top6": sorted(said - allowed)}


def causal_flags(text: str) -> list[str]:
    return sorted({m.group(0).lower() for m in CAUSAL.finditer(text)})
