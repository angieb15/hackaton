"""
Train the gel classifier on PHOTOS of "9 IF" sheets (a folder of photos + answers.csv).

    python train_model.py --photos path/to/IFE_train/train

answers.csv columns used: image, sample (1..9), answer
("Negative", "IgG-κ", ..., "Free λ"; any combination - Biclonal, Triclonal, "+ Free" - = biclonal).
The sheet is found in every photo exactly as the app does it (sheet.split_if9), so the
corner columns of the CSV are not needed.

Saves models/ife_model.joblib and models/base_features.npz (the numbers measured on every
training sample - the app's retraining starts from them). Settings are the ones chosen
step by step in training/ife_photos (C=0.01, thresholds 0.9 / 0.3).
"""
from __future__ import annotations

import argparse
import csv
import os
from collections import Counter, defaultdict

import cv2
import numpy as np

from model import DEFAULT_MODEL, GelModel, dataset_label, extract_features, fit, make_classifier
from sheet import split_if9


def load_photos(root):
    rows = list(csv.DictReader(open(os.path.join(root, "answers.csv"), encoding="utf-8-sig")))
    by = defaultdict(list)
    for r in rows:
        by[r["image"]].append(r)
    X, y = [], []
    for img_name in sorted(by):
        img = cv2.imread(os.path.join(root, img_name))
        if img is None:
            raise SystemExit(f"cannot read {img_name}")
        cells = {c["position"]: c["image"] for c in split_if9(img)}
        for r in by[img_name]:
            X.append(extract_features(cells[int(r["sample"])]))
            y.append(dataset_label(r["answer"]))
    return np.stack(X), np.array(y), len(by)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", required=True, help="folder with the sheet photos and answers.csv")
    ap.add_argument("--out", default=DEFAULT_MODEL)
    a = ap.parse_args()
    X, y, n = load_photos(a.photos)
    print(f"{n} photos, {len(y)} samples:", dict(Counter(y.tolist())))
    gm = GelModel(fit(make_classifier(), X, y), sorted(set(y.tolist())))
    gm.save(a.out)
    np.savez_compressed(os.path.join(os.path.dirname(a.out), "base_features.npz"), X=X.astype(np.float32), y=y)
    print(f"saved {a.out}  (accuracy on its own training samples: {(gm.predict_X(X) == y).mean():.3f} - "
          "not a test; see training/ife_photos for the honest numbers)")


if __name__ == "__main__":
    main()
