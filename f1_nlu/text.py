"""Text normalisation and tokenisation with character offsets."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)


def strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c))


def norm_token(tok: str) -> str:
    """lower-case, accent-free, no possessive 's, no apostrophes (O'Brien -> obrien)."""
    tok = strip_accents(tok).lower().replace("’", "'")
    if tok.endswith("'s"):
        tok = tok[:-2]
    return tok.replace("'", "")


def norm_phrase(s: str) -> str:
    """Normalise a name/phrase to space-separated normalised tokens (hyphens split)."""
    return " ".join(norm_token(m.group()) for m in _TOKEN_RE.finditer(s))


def compact(s: str) -> str:
    return norm_phrase(s).replace(" ", "")


@dataclass(frozen=True)
class Token:
    norm: str
    raw: str
    start: int
    end: int
    index: int

    @property
    def is_capitalised(self) -> bool:
        return self.raw[:1].isupper()


def tokenize(text: str) -> list[Token]:
    toks = []
    for i, m in enumerate(_TOKEN_RE.finditer(text)):
        toks.append(Token(norm_token(m.group()), m.group(), m.start(), m.end(), i))
    return toks
