"""
Train the gel classifier.

Data = a folder of images + labels.csv (filename,label).
Labels: negative, G-K, G-L, A-K, A-L, M-K, M-L, free-K, free-L
(other labels such as "biclonal" are allowed too - every label is a class).

    # from an external / lab dataset (e.g. the 4000 images)
    python train_model.py --data path/to/dataset

    # from the station's own verified records (final_label column)
    python train_model.py --records storage/records.csv --images storage/images

    # combine both
    python train_model.py --data path/to/dataset --records storage/records.csv --images storage/images

20% of the data is held out and the agreement on it is printed.
"""
from __future__ import annotations

import argparse
import csv
import os
from collections import Counter

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from model import DEFAULT_MODEL, GelModel, extract_features


def load_pairs(args):
    pairs = []
    if args.data:
        with open(os.path.join(args.data, "labels.csv"), encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                pairs.append((os.path.join(args.data, r["filename"]), r["label"].strip()))
    if args.records:
        with open(args.records, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r.get("final_label") and r["final_label"] not in ("other", "review"):
                    pairs.append((os.path.join(args.images, r["image_file"]), r["final_label"]))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--records")
    ap.add_argument("--images", default="storage/images")
    ap.add_argument("--out", default=DEFAULT_MODEL)
    ap.add_argument("--test-size", type=float, default=0.2)
    args = ap.parse_args()

    pairs = load_pairs(args)
    if not pairs:
        raise SystemExit("no labelled images found")
    X, y, skipped = [], [], 0
    for i, (path, label) in enumerate(pairs):
        img = cv2.imread(path)
        if img is None:
            skipped += 1
            continue
        X.append(extract_features(img))
        y.append(label)
        if (i + 1) % 200 == 0:
            print(f"  features {i + 1}/{len(pairs)}")
    X, y = np.stack(X), np.array(y)
    print(f"{len(y)} images ({skipped} unreadable). classes: {dict(Counter(y))}")

    counts = Counter(y)
    strat = y if min(counts.values()) >= 2 else None
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=args.test_size,
                                          random_state=0, stratify=strat)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08,
                                         class_weight="balanced", random_state=0)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    print(f"\nHeld-out agreement: {(pred == yte).mean():.1%}  (n={len(yte)})\n")
    print(classification_report(yte, pred, zero_division=0))
    labels = sorted(set(map(str, y)))
    print("confusion (rows=true, cols=pred):", labels)
    print(confusion_matrix(yte, pred, labels=labels))

    clf.fit(X, y)                      # final model on all data
    GelModel(clf, labels).save(args.out)
    # keep the features of this base dataset: later model updates in the app
    # retrain on  base features + the lab's verified gels  (images not needed)
    feats = os.path.join(os.path.dirname(args.out), "base_features.npz")
    np.savez_compressed(feats, X=X.astype(np.float32), y=y.astype(str))
    print(f"\nsaved model -> {args.out}\nsaved base features -> {feats}")


if __name__ == "__main__":
    main()
