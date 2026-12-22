"""Metrics that matter for screening: sensitivity, specificity, whole answer."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from .labels import PATTERNS


def summarise(prob, y, thr=0.5) -> dict:
    prob, y = np.asarray(prob), np.asarray(y).astype(bool)
    pred = prob >= thr
    tp, fp, fn = (pred & y).sum(0), (pred & ~y).sum(0), (~pred & y).sum(0)
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    pos, ppos = y.any(1), pred.any(1)
    return {"exact": (pred == y).all(1).mean(), "macro_f1": f1.mean(), "micro_f1": 2 * tp.sum() / (2 * tp + fp + fn).sum(),
            "mAP": average_precision_score(y, prob, average="macro"),
            "sens_any": (ppos & pos).sum() / pos.sum(), "spec_any": (~ppos & ~pos).sum() / (~pos).sum(),
            "errors": int((pred != y).any(1).sum()), "n": len(y)}


def per_pattern(prob, y, thr=0.5) -> pd.DataFrame:
    pred, y = np.asarray(prob) >= thr, np.asarray(y).astype(bool)
    r = []
    for i, p in enumerate(PATTERNS):
        a, b = pred[:, i], y[:, i]
        tp, fp, fn, tn = (a & b).sum(), (a & ~b).sum(), (~a & b).sum(), (~a & ~b).sum()
        r.append(dict(pattern=p, n=b.sum(), sensitivity=tp / max(tp + fn, 1), specificity=tn / max(tn + fp, 1),
                      precision=tp / max(tp + fp, 1), f1=2 * tp / max(2 * tp + fp + fn, 1), fp=fp, fn=fn))
    return pd.DataFrame(r)


def bootstrap_ci(correct, groups, n=2000, seed=0):
    """95% CI of a mean, resampling whole gels (samples on a gel are not independent)."""
    g = pd.DataFrame({"c": np.asarray(correct, float), "g": groups}).groupby("g").c.agg(["sum", "count"]).to_numpy()
    ix = np.random.default_rng(seed).integers(0, len(g), (n, len(g)))
    s = g[ix].sum(1)
    return tuple(np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5]))
