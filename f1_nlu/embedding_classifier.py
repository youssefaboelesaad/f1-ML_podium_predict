"""Approach 2 - neural intent classification by embedding similarity.

How it works
  1. The example phrasings of every intent (f1_nlu/intents.py) are embedded ONCE.
  2. A new message is embedded and compared with every example by cosine similarity.
     An intent's score is its best-matching example.
  3. The nearest intent wins, unless
       * the best score is below MIN_SCORE, or
       * the best intent is too close to the second-best (gap < MARGIN)
     in which case the classifier returns UNCERTAIN and the app asks the user to rephrase.
     A message is NEVER sent to out_of_scope because its similarity is low: out_of_scope is a
     real intent with its own examples and must win like any other intent.

Embedding model: sentence-transformers/all-MiniLM-L6-v2 (22M parameters, 384 dimensions,
runs on CPU in milliseconds, trained for short-sentence similarity - exactly this task).
Entity names are masked before embedding ("Hamilton" -> "driver") so an unseen driver or
circuit does not move the vector; the intent is carried by the rest of the sentence.

TfidfEmbedder is an OFFLINE FALLBACK used only for tests when the model cannot be downloaded.
It is lexical, not neural: never report its numbers as the neural approach.
"""
from __future__ import annotations

import numpy as np

from .intents import UNCERTAIN
from .rule_classifier import Prediction

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class SentenceTransformerEmbedder:
    kind = "neural"

    def __init__(self, model_name: str = DEFAULT_MODEL, local_files_only: bool = False):
        from sentence_transformers import SentenceTransformer  # imported lazily: heavy dependency
        self.name = model_name
        self.model = SentenceTransformer(model_name, local_files_only=local_files_only)

    def fit(self, texts):
        return self

    def encode(self, texts) -> np.ndarray:
        return np.asarray(self.model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False))


class TfidfEmbedder:
    kind = "lexical-fallback"
    name = "tfidf-char-ngrams (offline fallback, NOT neural)"

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, lowercase=True)

    def fit(self, texts):
        self.vec.fit(list(texts))
        return self

    def encode(self, texts) -> np.ndarray:
        return self.vec.transform(list(texts)).toarray()  # rows are L2-normalised


def load_embedder(prefer_neural: bool = True, model_name: str = DEFAULT_MODEL):
    """Neural model when it can be loaded, otherwise the lexical fallback (with a printed warning)."""
    if prefer_neural:
        try:
            return SentenceTransformerEmbedder(model_name)
        except Exception as exc:  # no internet / package missing
            print(f"[embedding] could not load {model_name} ({type(exc).__name__}); using the offline TF-IDF fallback."
                  " Install sentence-transformers and allow the model download for the real neural run.")
    return TfidfEmbedder()


class EmbeddingIntentClassifier:
    name = "embedding_similarity"

    def __init__(self, embedder, min_score: float = 0.45, margin: float = 0.03):
        self.embedder = embedder
        self.min_score = min_score
        self.margin = margin
        self.labels: list[str] = []
        self.matrix: np.ndarray | None = None
        self.examples: list[str] = []

    def fit(self, examples: list[str], labels: list[str]):
        self.embedder.fit(examples)
        self.matrix = self.embedder.encode(examples)
        self.labels = list(labels)
        self.examples = list(examples)
        self._intents = sorted(set(labels))
        return self

    def scores(self, text: str) -> tuple[dict, str]:
        v = self.embedder.encode([text])[0]
        sims = self.matrix @ v
        per_intent, nearest = {}, {}
        for lab in self._intents:
            idx = [i for i, l in enumerate(self.labels) if l == lab]
            j = idx[int(np.argmax(sims[idx]))]
            per_intent[lab] = float(sims[j])
            nearest[lab] = self.examples[j]
        return per_intent, nearest

    def classify(self, text: str, counts: dict | None = None) -> Prediction:
        per_intent, nearest = self.scores(text)
        ranked = sorted(per_intent.items(), key=lambda kv: kv[1], reverse=True)
        (best, s1), (second, s2) = ranked[0], ranked[1]
        evidence = [(best, f"nearest example: {nearest[best]!r}", s1), (second, f"runner-up: {nearest[second]!r}", s2)]
        if s1 < self.min_score:
            return Prediction(UNCERTAIN, s1, s1 - s2, per_intent, evidence, self.name)
        if s1 - s2 < self.margin:
            return Prediction(UNCERTAIN, s1, s1 - s2, per_intent, evidence, self.name)
        return Prediction(best, s1, s1 - s2, per_intent, evidence, self.name)
