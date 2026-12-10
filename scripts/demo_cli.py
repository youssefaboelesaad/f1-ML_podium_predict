#!/usr/bin/env python
"""Talk to the NLU stage in the terminal (useful for the demo and for the other members).

    F1_DATA_DIR=/path/to/milestone1/csvs python scripts/demo_cli.py --mode embedding
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from f1_nlu.cache import Session  # noqa: E402
from f1_nlu.gazetteer import Gazetteer  # noqa: E402
from f1_nlu.pipeline import NLUPipeline  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["rule", "embedding"], default="rule")
ap.add_argument("--data-dir", default=os.environ.get("F1_DATA_DIR") or
                os.path.join(os.path.dirname(__file__), "..", "tests", "fixtures"))
a = ap.parse_args()
pipe = NLUPipeline(Gazetteer.from_csv_dir(a.data_dir), mode=a.mode)
session = Session()
print(f"classifier: {a.mode}   data: {a.data_dir}   (empty line to quit)")
while True:
    try:
        msg = input("\nyou> ").strip()
    except EOFError:
        break
    if not msg:
        break
    r = pipe.process(msg, session)
    print(f"status={r.status}  intent={r.intent}  via={r.intent_source or '-'}  confidence={r.confidence}")
    if r.message:
        print("assistant>", r.message)
    if r.params:
        print("params:", json.dumps(r.params, ensure_ascii=False))
    if r.prefill:
        print("prefill:", json.dumps(r.prefill, ensure_ascii=False, default=str))
    print("cache:", json.dumps(r.cache_after, ensure_ascii=False))
