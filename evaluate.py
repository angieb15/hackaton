"""
Compare algorithm calls with ground-truth labels (synthetic or real).

    python evaluate.py --data data/synthetic
labels.csv format: filename,label   (label: negative / G-K / ... / free-L)
For real lab gels the label is the human interpreter's result - this is exactly
the "agreement rate algorithm vs. interpreter" success metric (target >= 90%).
"""
from __future__ import annotations

import argparse
import csv
import os
from collections import Counter, defaultdict

from gel_analyzer import Config, analyze_file


def result_to_label(res) -> str:
    if res.category == "negative":
        return "negative"
    if res.category == "monoclonal":
        return f"{res.heavy}-{res.light}"
    if res.heavy is None and res.light:
        return f"free-{res.light}"
    return "review"


def evaluate(data_dir: str, cfg: Config | None = None, verbose=False):
    with open(os.path.join(data_dir, "labels.csv")) as f:
        rows = list(csv.DictReader(f))
    ok, conf = 0, defaultdict(Counter)
    for r in rows:
        pred = result_to_label(analyze_file(os.path.join(data_dir, r["filename"]), cfg))
        conf[r["label"]][pred] += 1
        ok += pred == r["label"]
        if verbose and pred != r["label"]:
            print(f"  MISS {r['filename']}: true={r['label']} pred={pred}")
    acc = ok / len(rows)
    print(f"\nAgreement: {ok}/{len(rows)} = {acc:.1%}\n")
    preds = sorted({p for c in conf.values() for p in c})
    print("true \\ pred".ljust(12) + "".join(p[:8].rjust(9) for p in preds))
    for t in sorted(conf):
        print(t.ljust(12) + "".join(str(conf[t][p]).rjust(9) for p in preds))
    return acc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    evaluate(a.data, verbose=a.verbose)
