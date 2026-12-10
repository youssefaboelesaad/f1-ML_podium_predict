"""Approach 1 - rule-based intent classification (keyword + paraphrase patterns).

Every intent owns a list of weighted signals.  A signal is a regular expression (so a
reworded question such as "quickest stop" / "fastest pit stop" / "shortest time in the pits"
still matches), or an entity-count condition from the extractor (e.g. two drivers named ->
head-to-head).  The intent with the highest total wins; the matched signals are returned so
the decision is traceable.

  * nothing reaches MIN_SCORE and the text has no Formula 1 vocabulary -> out_of_scope
  * nothing reaches MIN_SCORE but it is clearly about F1               -> uncertain (ask to rephrase)
  * the two best intents are (almost) tied                              -> uncertain (ask to rephrase)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .aliases import F1_VOCAB
from .intents import LABELS, OUT_OF_SCOPE, PODIUM_PREDICTION, UNCERTAIN
from .text import strip_accents

MIN_SCORE = 2.0
TIE_MARGIN = 0.25


@dataclass
class Prediction:
    label: str                      # an intent label or UNCERTAIN
    score: float = 0.0              # best score
    margin: float = 0.0             # best minus second best
    scores: dict = field(default_factory=dict)
    evidence: list = field(default_factory=list)
    method: str = ""


def _rx(pattern: str):
    c = re.compile(pattern)
    return lambda ctx: bool(c.search(ctx["t"]))


def _rx_not(pattern: str, not_pattern: str):
    a, b = re.compile(pattern), re.compile(not_pattern)
    return lambda ctx: bool(a.search(ctx["t"])) and not b.search(ctx["t"])


def _cnt(slot: str, lo: int = 1, hi: int = 99):
    return lambda ctx: lo <= ctx["n"].get(slot, 0) <= hi


def _all(*fns):
    return lambda ctx: all(f(ctx) for f in fns)


METRIC = r"\b(wins?|won|victor(?:y|ies)|podiums?|points?|scor\w+|finish\w*|results?|dnfs?|best|titles?)\b"

# (weight, predicate, tag)
RULES: dict[str, list] = {
    PODIUM_PREDICTION: [
        (3.0, _rx(r"\bpredict\w*"), "predict"),
        (3.0, _rx(r"\bforecast\w*"), "forecast"),
        (3.0, _rx(r"\b(chances?|probability|odds|likelihood)\b"), "chances/probability"),
        (3.0, _rx(r"\bhow likely\b|\blikely to\b|\bunlikely to\b"), "likely"),
        (3.0, _rx(r"\b(run|use|apply) the (podium )?(model|prediction)\b|\bthe model\b"), "use the model"),
        (3.0, _rx(r"\b(will|can|could|would|might)\b.{0,40}\b(podium|top (?:3|three))\b"), "modal + podium"),
        (2.0, _rx(r"\bif (he|she|they|\w+) (start|qualif|line|grid|get)\w*"), "hypothetical start"),
        (1.5, _rx(r"\bstarting (from |in |on )?(p\d+|\d+(st|nd|rd|th)|pole|second|third|fourth|fifth|sixth)\b"), "starting from slot"),
    ],
    "head_to_head": [
        (3.0, _rx(r"\b(vs\.?|versus|head[- ]?to[- ]?head|teammates?|team-?mates?|compare[ds]?|comparison)\b"), "vs/teammates/compare"),
        (2.5, _rx(r"\b(ahead of|behind|beat|beaten|outscor\w+|outperform\w*|out-?qualif\w+|came out on top|better record|shared a garage)\b"), "ahead/beat"),
        (2.0, _rx(r"\bwho (finished|was|had|scored|did|came|is|beat) (ahead|better|faster|quicker|more|the better)\b"), "who was ahead"),
        (2.0, _cnt("driver", 2), "two drivers named"),
        (1.0, _all(_cnt("driver", 2), _rx(r"\b(or|and|vs|against|with)\b")), "two drivers joined"),
    ],
    "race_circuit_facts": [
        (3.0, _rx(r"\bwho (won|took the win|was on the podium|finished (first|second|third|1st|2nd|3rd|on the podium))\b"), "who won"),
        (1.0, _all(_rx(r"\bwho (won|took)\b"), _cnt("race", 1)), "who won + race"),
        (2.5, _rx(r"\b(winners?|winner of|top (three|3) finishers?|podium (at|of|in) the|on the podium at|finishers of)\b"), "winners/podium of race"),
        (3.5, _rx(r"\b(where is|where's|located|location|which (country|city)|what (country|city)|in what (country|city)|in which (country|city))\b"), "where/location"),
        (3.5, _rx(r"\b(which|what) races (were|have been|are|have)?\s?(held|hosted|run|staged|taken place)|\braces? (held|hosted|that took place|taken place) at\b|\b(hosted|host|hosts) (a |the )?(race|grand prix|grands prix)|how many (times|races|grands prix).{0,30}(hosted|held|staged)|have taken place\b"), "races held at"),
        (3.0, _rx(r"\b(what date|on what date|date of|which date|when (was|is|did|were)) .{0,40}(grand prix|gp|race)|\bwhat date\b|\bon what date\b"), "date of race"),
        (3.0, _rx(r"\bwinners? (at|of|in) (the )?\w+"), "list winners at"),
        (1.0, _all(_cnt("race", 1), _cnt("driver", 0, 0)), "race named, no driver"),
        (0.5, _cnt("circuit", 1), "circuit named"),
    ],
    "qualifying_grid": [
        (3.0, _rx(r"\b(poles?|pole position|pole sitter)\b"), "pole"),
        (3.0, _rx(r"\b(qualif\w*|q[123]|front row)\b"), "qualifying"),
        (3.0, _rx(r"\b(grid|starting (slot|position|spot|place)|lined up|lines up|started from|starts from|start(ed|s)? from)\b"), "grid"),
        (3.5, _rx(r"\b(gain(ed|s)?|made up|make up|climb(ed|s)?|lost|lose)\b.{0,25}\b(places?|positions?|spots?)\b|\b(places?|positions?) (gained|made up|lost)\b|\b(gap|difference) between (the )?grid\b|\bgrid and (the )?(flag|finish)\b"), "places gained"),
        (1.0, _rx(r"\btop (three|3|ten|10)\b.{0,20}\bqualif"), "top-n qualifying"),
    ],
    "pit_stops_strategy": [
        (4.0, _rx(r"\bpit[- ]?stops?\b|\bpit(?:s|ted|ting)?\b|\bpit crew\b|\bpit ?lane time\b"), "pit"),
        (4.0, _rx(r"\bstrategy\b|\bstrategies\b"), "strategy"),
        (4.0, _rx(r"\b(quickest|fastest|slowest|longest|shortest|best|worst) (pit )?stops?\b|\bstop durations?\b|\bstopp?(ed|ing) the (most|fewest)\b|\bhow many (times|stops)\b.{0,30}\b(stop|pit)\w*|\b(most|fewest) stops\b|\bhow many stops\b|\bstopped? \w* ?times\b"), "stop timing/count"),
        (2.0, _rx(r"\bstops?\b.{0,25}\b(per|made|durations?|times?)\b|\bdurations?\b|\bcrew\b"), "stop+per/made"),
    ],
    "season_history": [
        (4.5, _rx(r"\bwho (won|was|is) (the )?(drivers'? |world |constructors'? )?(champion(ship)?|title)\b|\bwho was champion\b|\bchampion in\b|\bworld champion\b"), "who was champion"),
        (4.0, _rx(r"\b(champion(ship)?|title winner|standings|points leader|top of the (table|standings)|led the (drivers|championship|standings)|finish(ed)? top)\b"), "championship/standings"),
        (3.5, _rx(r"\b(chang(e|ed|es)|switch(ed|es)?|mov(e|ed|es)|join(ed|s)?|left|transfer(red)?|swap(ped)?|signed)\b.{0,25}\b(teams?|constructors?|to|from|for|going into)\b|\bteam changes?\b|\bswitched\b"), "team changes"),
        (3.5, _rx(r"\bhow many (drivers|races|grands prix|rounds|teams|constructors)\b.{0,40}\b(season|calendar|competed|took part|raced|were there|participated|entered|in (19|20)\d\d)\b|\bcalendar\b"), "count in season"),
        (3.0, _rx(r"\b(drivers?|teams?) (per|in the) season\b|\bwho (raced|drove|competed) (in|for)\b|\bline-?up\b|\blist (all )?the drivers\b|\bdrivers who raced\b|\bdrivers? (raced|drove) for\b"), "who raced"),
        (1.0, _all(_cnt("season", 1), _cnt("driver", 0, 0), _cnt("circuit", 0, 0), _cnt("race", 0, 0)), "season-only question"),
    ],
    "driver_profile": [
        (4.0, _rx(r"\b(nationality|born|birth(day|date)?|date of birth|how old|debut|first (race|season)|driver number|race number|car number|number does|which number|shirt number|biography|bio\b|retire[d]?\b)\b|\bwhere (is|was) [\w' ]+ from\b|\bwhat country does\b|\bwhere is \w+ from\b|\bin what year .{0,30}first\b|\bwhat year .{0,30}first\b"), "bio facts"),
        (3.5, _rx(r"\b(which|what|list)\b.{0,25}\bteams?\b.{0,30}\b(driven|raced|competed|drove)\b|\bevery team\b.{0,30}\b(raced|drove|driven)\b|\bteams? (has|did|have)\b.{0,30}\b(driven|raced|driven for|raced for)\b|\bteam .{0,15} raced for\b"), "teams driven for"),
        (3.5, _rx(r"\bhow many (grands prix|races|grand prix|seasons|years)\b.{0,30}\b(start(ed)?|enter(ed)?|compete[d]?|active|career|did \w+ (race|start))\b|\bhow many years\b.{0,25}\bactive\b|\bin his career\b|\bhow many (races|grands prix) .{0,20}start\b"), "career span"),
        (2.0, _rx_not(r"\bcareer\b", r"\b(podiums?|wins?|points?|victor\w+|poles?)\b"), "career (no metric)"),
        (2.0, _rx(r"\btell me about\b"), "tell me about"),
    ],
    "driver_performance": [
        (2.0, _all(_cnt("driver", 1, 1), _rx(METRIC)), "one driver + metric"),
        (1.5, _all(_cnt("driver", 1, 1), _rx(r"\b(how many|how often|count|number of|total|average|typically|usually)\b")), "one driver + count"),
        (1.0, _rx(r"\b(career|per season|in total|average|typically)\b"), "career/average"),
        (1.5, _rx(r"\b(podiums?|victor(y|ies)|wins?)\b"), "wins/podiums"),
        (0.5, _rx(r"\b(in the points|points finish|finish(es|ed)? in the points)\b"), "in the points"),
    ],
    "constructor_performance": [
        (4.0, _rx(r"\b(reliab\w+|dependab\w+|mechanical|engine failures?|engine problems?|breakdowns?|retirement rate|unreliab\w+|power unit)\b"), "reliability"),
        (4.5, _rx(r"\bconstructors' |\bconstructors?'?s? (championships?|titles?|standings)\b"), "constructors' title"),
        (3.0, _rx(r"\bwhich (constructor|team|outfit|squad)s?\b|\b(team|constructor)s?'?s? (points|wins|results)\b"), "which team"),
        (2.5, _all(_cnt("constructor", 1), _cnt("driver", 0, 0), _rx(r"\b(points?|wins?|won|dnfs?|retire\w*|podiums?|titles?|total)\b")), "team + metric"),
        (1.0, _all(_cnt("constructor", 1), _cnt("driver", 0, 0)), "team named, no driver"),
        (2.0, _rx(r"\b(team|squad|outfit|constructor)s?\b.{0,40}\b(points|wins|failures|retire\w*|dnfs?)\b"), "team words"),
    ],
}

OOS_RULES = [
    (6.0, _rx(r"\b(weather|temperature|raining|rain on|humidity|degrees)\b"), "weather"),
    (4.5, _rx(r"\b(greatest|goat|favou?rite|overrated|most talented|best driver|best (ever|of all time))\b|\bin your opinion\b|\bdo you (think|like|believe)\b|\ball time\b"), "opinion"),
    (4.5, _rx(r"\b(net worth|salary|salaries|earn(s|ing)?|paid|how much (money|does|do|is)|ticket|prices?|prize money|budget)\b"), "money"),
    (6.0, _rx(r"\bwho will win\b|\b(is|are) going to win\b|\bwill win (the )?(next|20\d\d)\b|\bnext (year|season)'?s? (champion|winner)\b|\bwho is going to win\b"), "future winner"),
    (4.5, _rx(r"\b(dating|girlfriend|boyfriend|wife|married|scandal|rumou?rs?|gossip|news)\b|\bwhy did .{0,30}(leave|quit|sack|fire)\b"), "private/news"),
    (4.5, _rx(r"\b(tyre|tire)s? (compound|type|choice)\b|\bcompounds?\b|\bwhat (engine|tyres?|tires?|chassis)\b|\bhorsepower\b|\baerodynamic\w*\b|\bdrs\b|\bset-?up\b"), "technical spec not in graph"),
    (6.0, _rx(r"\b(recipe|bake|cook\w*|restaurant|capital of|square root|translate|poem|joke|stock market|quantum|bitcoin|movie|song|football|soccer|nba|politic\w*|president|calculate|python|write me)\b"), "non-F1"),
    (6.0, _rx(r"^\s*(hi|hello|hey|thanks|thank you|thx|good (morning|evening|afternoon)|bye)\b[\s!.?]*$"), "greeting"),
]


class RuleBasedClassifier:
    name = "rule_based"

    def classify(self, text: str, counts: dict | None = None) -> Prediction:
        t = strip_accents(text).lower().replace("’", "'")
        ctx = {"t": t, "n": counts or {}}
        scores = {label: 0.0 for label in LABELS}
        evidence: list = []

        for label, rules in RULES.items():
            for weight, fn, tag in rules:
                if fn(ctx):
                    scores[label] += weight
                    evidence.append((label, tag, weight))
        for weight, fn, tag in OOS_RULES:
            if fn(ctx):
                scores[OUT_OF_SCOPE] += weight
                evidence.append((OUT_OF_SCOPE, tag, weight))

        # a strong prediction cue means "prediction", even if grid/pole/qualifying words also appear
        if any(l == PODIUM_PREDICTION and w >= 3.0 for l, _, w in evidence):
            scores[PODIUM_PREDICTION] += 2.5

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        (best, s1), (_, s2) = ranked[0], ranked[1]
        words = set(re.findall(r"[a-z0-9]+", t))
        f1_signal = bool(words & F1_VOCAB) or any(ctx["n"].get(k, 0) for k in ("driver", "constructor", "circuit", "race", "season"))

        if s1 < MIN_SCORE:
            label = UNCERTAIN if f1_signal else OUT_OF_SCOPE
            return Prediction(label, s1, s1 - s2, scores, evidence, self.name)
        if s1 - s2 < TIE_MARGIN:
            return Prediction(UNCERTAIN, s1, s1 - s2, scores, evidence, self.name)
        return Prediction(best, s1, s1 - s2, scores, evidence, self.name)
