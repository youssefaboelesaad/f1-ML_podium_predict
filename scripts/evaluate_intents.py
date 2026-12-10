#!/usr/bin/env python
"""Section 1.a evaluation: accuracy + confusion matrix for the rule-based and the neural
(embedding-similarity) intent classifiers on the SAME labelled set.

    python scripts/evaluate_intents.py                       # uses F1_DATA_DIR, MiniLM if it can be loaded
    python scripts/evaluate_intents.py --calibrate           # also tune min-score / margin on the DEV split
    python scripts/evaluate_intents.py --embedder tfidf      # offline lexical fallback (NOT the neural model)

The labelled set (data/intent_eval_set.csv) has a `split` column: `dev` is used to calibrate
the embedding thresholds, `test` is only reported.  Numbers are printed for dev, test and all.
Strict accuracy counts "uncertain" (ask the user to rephrase) as wrong; coverage and accuracy
on answered questions are also reported.
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from f1_nlu.embedding_classifier import (EmbeddingIntentClassifier, SentenceTransformerEmbedder,  # noqa: E402
                                          TfidfEmbedder)
from f1_nlu.gazetteer import Gazetteer  # noqa: E402
from f1_nlu.intents import LABELS, UNCERTAIN  # noqa: E402
from f1_nlu.pipeline import NLUPipeline  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def load_eval(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))


def decide(scores: dict, min_score: float, margin: float) -> str:
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    (best, s1), (_, s2) = ranked[0], ranked[1]
    if s1 < min_score or s1 - s2 < margin:
        return UNCERTAIN
    return best


def metrics(y_true, y_pred):
    n = len(y_true)
    correct = sum(t == p for t, p in zip(y_true, y_pred))
    answered = [(t, p) for t, p in zip(y_true, y_pred) if p != UNCERTAIN]
    return {"n": n, "accuracy_strict": correct / n if n else 0.0,
            "coverage": len(answered) / n if n else 0.0,
            "accuracy_on_answered": (sum(t == p for t, p in answered) / len(answered)) if answered else 0.0,
            "uncertain": n - len(answered)}


def confusion(y_true, y_pred):
    cols = LABELS + [UNCERTAIN]
    m = pd.DataFrame(0, index=LABELS, columns=cols)
    for t, p in zip(y_true, y_pred):
        m.loc[t, p] += 1
    return m


def save_confusion(m: pd.DataFrame, title: str, path_png: str, path_csv: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    m.to_csv(path_csv)
    fig, ax = plt.subplots(figsize=(10, 7.5))
    sns.heatmap(m, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax, linewidths=.5, linecolor="#ddd")
    ax.set_xlabel("predicted intent")
    ax.set_ylabel("true intent")
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    plt.tight_layout()
    fig.savefig(path_png, dpi=150)
    plt.close(fig)


def per_intent(y_true, y_pred):
    rows = []
    for lab in LABELS:
        tp = sum(t == lab and p == lab for t, p in zip(y_true, y_pred))
        fp = sum(t != lab and p == lab for t, p in zip(y_true, y_pred))
        fn = sum(t == lab and p != lab for t, p in zip(y_true, y_pred))
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        rows.append({"intent": lab, "precision": pr, "recall": rc,
                     "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0, "support": tp + fn})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.environ.get("F1_DATA_DIR"))
    ap.add_argument("--eval-set", default=os.path.join(ROOT, "data", "intent_eval_set.csv"))
    ap.add_argument("--embedder", choices=["neural", "tfidf"], default="neural")
    ap.add_argument("--min-score", type=float, default=0.45)
    ap.add_argument("--margin", type=float, default=0.03)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "reports"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    data_dir, synthetic = a.data_dir, False
    if not data_dir:
        data_dir, synthetic = os.path.join(ROOT, "tests", "fixtures"), True
        print("!! F1_DATA_DIR not set: using the small SYNTHETIC test fixture. Do not report these numbers.")
    gaz = Gazetteer.from_csv_dir(data_dir)

    if a.embedder == "neural":
        embedder = SentenceTransformerEmbedder()      # raises if the model cannot be loaded: no silent fallback
    else:
        embedder = TfidfEmbedder()
        print("!! Using the TF-IDF fallback: this is a lexical baseline, NOT the neural approach.")
    pipe = NLUPipeline(gaz, mode="rule", embedder=embedder, build_embedding=True,
                       min_score=a.min_score, margin=a.margin)

    rows = load_eval(a.eval_set)
    assert len(rows) >= 50 and all(sum(r["intent"] == l for r in rows) >= 4 for l in LABELS), "need >=4 per intent"
    out = [pipe.classify_text(r["question"]) for r in rows]
    y = [r["intent"] for r in rows]
    split = np.array([r["split"] for r in rows])

    min_score, margin = a.min_score, a.margin
    if a.calibrate:
        dev = [i for i, s in enumerate(split) if s == "dev"]
        best = (-1, None)
        for ms in np.arange(0.10, 0.80, 0.025):
            for mg in np.arange(0.0, 0.12, 0.005):
                acc = np.mean([decide(out[i]["embedding"].scores, ms, mg) == y[i] for i in dev])
                if acc > best[0] + 1e-9 or (abs(acc - best[0]) < 1e-9 and ms > best[1][0]):
                    best = (acc, (float(ms), float(mg)))
        min_score, margin = best[1]
        print(f"calibrated on DEV: min_score={min_score:.3f} margin={margin:.3f} (dev strict accuracy {best[0]:.3f})")

    pred_rule = [o["rule"].label for o in out]
    pred_emb = [decide(o["embedding"].scores, min_score, margin) for o in out]

    result = {"data": "synthetic fixture" if synthetic else data_dir, "embedder": embedder.name,
              "embedder_kind": embedder.kind, "min_score": min_score, "margin": margin,
              "label_counts": dict(Counter(y)), "n_questions": len(rows)}
    for name, pred in (("rule_based", pred_rule), ("embedding", pred_emb)):
        result[name] = {}
        for part, mask in (("all", np.ones(len(rows), bool)), ("dev", split == "dev"), ("test", split == "test")):
            idx = np.where(mask)[0]
            result[name][part] = metrics([y[i] for i in idx], [pred[i] for i in idx])
        save_confusion(confusion(y, pred), f"{name}: confusion matrix on all {len(y)} labelled questions"
                       + (" [SYNTHETIC FIXTURE]" if synthetic else ""),
                       os.path.join(a.out, f"confusion_{name}.png"), os.path.join(a.out, f"confusion_{name}.csv"))
        per_intent(y, pred).round(3).to_csv(os.path.join(a.out, f"per_intent_{name}.csv"), index=False)

    errs = []
    for r, o, pr, pe in zip(rows, out, pred_rule, pred_emb):
        if pr != r["intent"] or pe != r["intent"]:
            errs.append({"id": r["id"], "split": r["split"], "question": r["question"], "true": r["intent"],
                         "rule": pr, "embedding": pe, "masked": o["masked"],
                         "emb_score": round(o["embedding"].score, 3), "emb_margin": round(o["embedding"].margin, 3)})
    pd.DataFrame(errs).to_csv(os.path.join(a.out, "intent_errors.csv"), index=False)
    with open(os.path.join(a.out, "intent_results.json"), "w") as fh:
        json.dump(result, fh, indent=2)

    print(f"\nembedder: {embedder.name}   labelled questions: {len(rows)}   data: {result['data']}")
    print(f"{'approach':<12}{'set':<6}{'n':>4}{'strict acc':>12}{'coverage':>10}{'acc answered':>14}")
    for name in ("rule_based", "embedding"):
        for part in ("all", "dev", "test"):
            m = result[name][part]
            print(f"{name:<12}{part:<6}{m['n']:>4}{m['accuracy_strict']:>12.3f}{m['coverage']:>10.3f}{m['accuracy_on_answered']:>14.3f}")
    print(f"\nerrors written to {a.out}/intent_errors.csv ({len(errs)} rows); confusion matrices as PNG+CSV in {a.out}/")


if __name__ == "__main__":
    main()
