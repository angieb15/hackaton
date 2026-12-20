"""
Train the gel classifier.

    # from the IFE gel9 dataset (sheets of 9 + train/val answers CSV)
    python train_model.py --gel9 path/to/IFE_gel9_dataset

    # from a folder of single-sample pictures + labels.csv (filename,label)
    python train_model.py --data path/to/dataset

    # add the station's own verified records (final_label column)
    python train_model.py --gel9 DIR --records storage/records.csv --images storage/images

Labels: negative, G-K, G-L, A-K, A-L, M-K, M-L, free-K, free-L

gel9: the model is trained on the train sheets (+ 2 slightly shifted / resized
copies of every sample, so a less exact cut by the app does not matter), and
measured on the validation sheets, which it never saw. A report is written to
models/validation_report.json. With --final the model saved is then retrained
on train + validation.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from model import DATASET_IDS, DATASET_CLASSES, DEFAULT_MODEL, GelModel, extract_features, fit, make_classifier

ORDER = ["negative", "G-K", "G-L", "A-K", "A-L", "M-K", "M-L", "free-K", "free-L"]


# --------------------------------------------------------------------------- #
# gel9 dataset
# --------------------------------------------------------------------------- #
def _sheet(args):
    root, path, rows, copies, seed = args
    img = cv2.imread(os.path.join(root, path))
    if img is None:
        return []
    H, W = img.shape[:2]
    rng = np.random.default_rng(seed)
    out = []
    for r in rows:
        x0, y0, x1, y1 = (int(float(r[q])) for q in ("sample_x0", "sample_y0", "sample_x1", "sample_y1"))
        label = DATASET_CLASSES[DATASET_IDS[int(r["label"])]]
        out.append((extract_features(img[y0:y1, x0:x1]), label, r["gel_id"], int(r["position"]), 0))
        for c in range(copies):                       # jittered copies (augmentation)
            dx, dy = rng.integers(-10, 11), rng.integers(-30, 31)
            s = 1 + rng.uniform(-0.03, 0.03)
            w, h = (x1 - x0) * s, (y1 - y0) * s
            cx, cy = (x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy
            a, b = int(max(0, cx - w / 2)), int(max(0, cy - h / 2))
            e, d = int(min(W, cx + w / 2)), int(min(H, cy + h / 2))
            out.append((extract_features(img[b:d, a:e]), label, r["gel_id"], int(r["position"]), c + 1))
    return out


def load_gel9(root, split, copies=0, workers=4):
    path = os.path.join(root, f"{split}_answers.csv")
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    sheets = {}
    for r in rows:
        sheets.setdefault(r["path"], []).append(r)
    jobs = [(root, p, rr, copies, i) for i, (p, rr) in enumerate(sorted(sheets.items()))]
    with ProcessPoolExecutor(workers) as ex:
        res = [x for part in ex.map(_sheet, jobs, chunksize=4) for x in part]
    X = np.stack([r[0] for r in res])
    y = np.array([r[1] for r in res])
    meta = [(r[2], r[3], r[4]) for r in res]
    print(f"{split}: {len(sheets)} sheets, {sum(m[2] == 0 for m in meta)} samples"
          + (f" (+{copies} shifted copies each)" if copies else ""))
    return X, y, meta


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def report(y, pred, title=""):
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
    labels = [l for l in ORDER if l in set(y) | set(pred)]
    p, r, f, n = precision_recall_fscore_support(y, pred, labels=labels, average=None, zero_division=0)
    pos_true, pos_pred = y != "negative", pred != "negative"
    tp, fn = int((pos_true & pos_pred).sum()), int((pos_true & ~pos_pred).sum())
    tn, fp = int((~pos_true & ~pos_pred).sum()), int((~pos_true & pos_pred).sum())
    out = {
        "n": int(len(y)),
        "accuracy": float((y == pred).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "m_protein": {"sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1),
                      "ppv": tp / max(tp + fp, 1), "npv": tn / max(tn + fn, 1),
                      "tp": tp, "fn": fn, "tn": tn, "fp": fp},
        "type_correct_when_detected": float((y[pos_true & pos_pred] == pred[pos_true & pos_pred]).mean())
        if tp else None,
        "per_class": {l: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "n": int(n[i])}
                      for i, l in enumerate(labels)},
        "labels": labels,
        "confusion": confusion_matrix(y, pred, labels=labels).tolist(),
    }
    if title:
        print(f"\n===== {title} =====")
    print(f"accuracy {out['accuracy']:.4f}   balanced accuracy {out['balanced_accuracy']:.4f}   "
          f"macro-F1 {out['macro_f1']:.4f}   (n={out['n']})")
    m = out["m_protein"]
    print(f"M-protein found?  sensitivity {m['sensitivity']:.4f}  specificity {m['specificity']:.4f}  "
          f"missed {m['fn']}  false alarms {m['fp']}")
    print(f"{'class':10s}{'precision':>10s}{'recall':>9s}{'F1':>8s}{'n':>6s}")
    for l, v in out["per_class"].items():
        print(f"{l:10s}{v['precision']:10.3f}{v['recall']:9.3f}{v['f1']:8.3f}{v['n']:6d}")
    print("confusion (rows = true, columns = model):")
    print("          " + "".join(f"{l:>8s}" for l in labels))
    for l, row in zip(labels, out["confusion"]):
        print(f"{l:10s}" + "".join(f"{v:8d}" for v in row))
    return out


# --------------------------------------------------------------------------- #
# folder / records
# --------------------------------------------------------------------------- #
def load_pairs(args):
    pairs = []
    if args.data:
        with open(os.path.join(args.data, "labels.csv"), encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                pairs.append((os.path.join(args.data, r["filename"]), r["label"].strip()))
    if args.records:
        with open(args.records, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r.get("final_label") in ORDER and r.get("verdict") != "inconclusive":
                    pairs.append((os.path.join(args.images, r["image_file"]), r["final_label"]))
    X, y = [], []
    for path, label in pairs:
        img = cv2.imread(path)
        if img is not None:
            X.append(extract_features(img)); y.append(label)
    return (np.stack(X), np.array(y)) if X else (None, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gel9")
    ap.add_argument("--data")
    ap.add_argument("--records")
    ap.add_argument("--images", default="storage/images")
    ap.add_argument("--out", default=DEFAULT_MODEL)
    ap.add_argument("--copies", type=int, default=2, help="shifted copies per gel9 train sample")
    ap.add_argument("--final", action="store_true", help="gel9: save a model retrained on train + val")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    models_dir = os.path.dirname(args.out)

    Xe, ye = load_pairs(args)
    if args.gel9:
        Xt, yt, mt = load_gel9(args.gel9, "train", args.copies, args.workers)
        Xv, yv, _ = load_gel9(args.gel9, "val", 0, args.workers)
        if Xe is not None:
            Xt, yt = np.concatenate([Xt, Xe]), np.concatenate([yt, ye])
        print("train classes:", dict(Counter(map(str, yt[[m[2] == 0 for m in mt] + [True] * (len(yt) - len(mt))]))))
        gm = GelModel(fit(make_classifier(), Xt, yt), ORDER)
        rep = report(yv, gm.predict_X(Xv), "VALIDATION (sheets the model never saw)")
        rep["threshold"] = gm.neg_threshold
        os.makedirs(models_dir, exist_ok=True)
        with open(os.path.join(models_dir, "validation_report.json"), "w") as f:
            json.dump(rep, f, indent=1)
        if args.final:
            Xt, yt = np.concatenate([Xt, Xv]), np.concatenate([yt, yv])
            gm = GelModel(fit(make_classifier(), Xt, yt), ORDER)
        base_X = Xt
        base_y = yt
    else:
        if Xe is None:
            raise SystemExit("no labelled images found (use --gel9, --data or --records)")
        from sklearn.model_selection import train_test_split
        strat = ye if min(Counter(ye).values()) >= 2 else None
        Xa, Xb, ya, yb = train_test_split(Xe, ye, test_size=0.2, random_state=0, stratify=strat)
        report(yb, GelModel(fit(make_classifier(), Xa, ya), ORDER).predict_X(Xb), "HELD-OUT 20%")
        gm = GelModel(fit(make_classifier(), Xe, ye), ORDER)
        base_X, base_y = Xe, ye

    gm.save(args.out)
    # features of the base dataset: model updates in the app retrain on
    # base features + the lab's verified gels (the images are not needed)
    feats = os.path.join(models_dir, "base_features.npz")
    np.savez_compressed(feats, X=base_X.astype(np.float16), y=base_y.astype(str))
    print(f"\nsaved model -> {args.out}\nsaved base features -> {feats} ({len(base_y)} rows)")


if __name__ == "__main__":
    main()
