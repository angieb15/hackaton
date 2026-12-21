"""
Train the gel classifier on "9 IF" sheets (a folder of sheet images + answers.csv).

    python train_model.py --if9 path/to/gels100                      # every sheet in the folder
    python train_model.py --if9 path/to/gels100 --exclude val.txt    # leave out sheets (one file name per line)

answers.csv columns used: image, sample (1..9), answer
("Negative", "IgG-κ", ..., "Free λ"; any combination such as "IgA-κ + Free κ" = biclonal).

Saves models/ife_model.joblib and models/base_features.npz (the numbers measured on
every training sample - the app's retraining starts from them). Settings are the ones
chosen step by step in training/if9 (C=0.01, balanced, thresholds 0.5 / 0.4).

The model shipped with the app was trained on the 80 train sheets only; the 20
validation sheets were used once for the final test (training/if9/README.md).
"""
from __future__ import annotations

import argparse
import csv
import os
from collections import Counter

import cv2
import numpy as np

from model import DEFAULT_MODEL, GelModel, dataset_label, extract_features, fit, make_classifier
from sheet import split_if9


def load_if9(root, exclude=()):
    rows = list(csv.DictReader(open(os.path.join(root, "answers.csv"), encoding="utf-8-sig")))
    rows = [r for r in rows if r["image"] not in exclude]
    X, y, cache = [], [], {}
    for r in rows:
        if r["image"] not in cache:
            img = cv2.imread(os.path.join(root, r["image"]))
            if img is None:
                raise SystemExit(f"cannot read {r['image']}")
            cache[r["image"]] = {c["position"]: c["image"] for c in split_if9(img)}
        X.append(extract_features(cache[r["image"]][int(r["sample"])]))
        y.append(dataset_label(r["answer"]))
    return np.stack(X), np.array(y), len(cache)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--if9", required=True, help="folder with the sheet images and answers.csv")
    ap.add_argument("--exclude", help="text file: sheet image names to leave out (e.g. a locked validation set)")
    ap.add_argument("--out", default=DEFAULT_MODEL)
    a = ap.parse_args()
    exclude = set()
    if a.exclude:
        exclude = {ln.strip() for ln in open(a.exclude, encoding="utf-8") if ln.strip()}
    X, y, n = load_if9(a.if9, exclude)
    print(f"{n} sheets, {len(y)} samples:", dict(Counter(y.tolist())))
    gm = GelModel(fit(make_classifier(), X, y), sorted(set(y.tolist())))
    gm.save(a.out)
    np.savez_compressed(os.path.join(os.path.dirname(a.out), "base_features.npz"), X=X.astype(np.float32), y=y)
    pred = gm.predict_X(X)
    print(f"saved {a.out}  (accuracy on its own training samples: {(pred == y).mean():.3f} - "
          "not a test, see training/if9 for the honest numbers)")


if __name__ == "__main__":
    main()
