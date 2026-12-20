"""
Machine-learning layer on top of gel_analyzer.

Features per gel (position-independent where it matters):
  * per lane: densitometry profile and top-hat ("narrow band") profile,
    resampled to a fixed number of bins and normalised
  * per heavy/light pair: co-localisation score = max over positions of
    min(tophat_heavy, tophat_light)  -> "is there a narrow band at the SAME
    height in G and K?" which is exactly what a human looks for
  * per lane: strongest narrow band height and width

Classifier: gradient-boosted trees (scikit-learn). Trains in seconds-minutes on
4000 images on a normal laptop, no GPU needed.
"""
from __future__ import annotations

import os
import warnings
from typing import Optional

import joblib
import numpy as np
from scipy.ndimage import grey_opening
from scipy.signal import peak_widths

from gel_analyzer import (HEAVY, LANES, LIGHT, Config, find_gel_box, lane_profile,
                          split_lanes, stain_map)

BINS = 48
_RES = getattr(__import__("sys"), "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = os.path.join(_RES, "models", "ife_model.joblib")


def extract_features(img_bgr: np.ndarray, cfg: Optional[Config] = None) -> np.ndarray:
    cfg = cfg or Config()
    stain = stain_map(img_bgr)
    box = find_gel_box(stain, cfg)
    x0, y0, x1, y1 = box
    gel_h = y1 - y0
    bounds = split_lanes(stain, box, cfg)

    sig, th = {}, {}
    for name, xr in zip(LANES, bounds):
        p, b = lane_profile(stain, xr, (y0, y1), cfg)
        sig[name] = p - b
        th[name] = p - grey_opening(p, size=max(5, int(cfg.tophat_frac * gel_h)))
    norm = max(1.0, max(float(s.max()) for s in sig.values()))

    grid = np.linspace(0, gel_h - 1, BINS)
    feats = []
    for n in LANES:
        feats.append(np.interp(grid, np.arange(gel_h), sig[n]) / norm)
        feats.append(np.interp(grid, np.arange(gel_h), th[n]) / norm)
    # narrow-band summary per lane
    summ = []
    for n in LANES:
        t = th[n]
        i = int(np.argmax(t))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            w = float(peak_widths(t, [i], rel_height=0.5)[0][0]) if t[i] > 0 else 0.0
        summ += [t[i] / norm, w / gel_h, t[i] / max(sig[n][i], 1.0)]
    # heavy/light co-localisation
    tol = max(1, int(cfg.match_tol_frac * gel_h / 2))
    pair = []
    for h in HEAVY:
        for l in LIGHT:
            lmax = np.maximum.reduce([np.roll(th[l], k) for k in range(-tol, tol + 1)])
            pair.append(float(np.max(np.minimum(th[h], lmax))) / norm)
    # light chain alone (free light chain): light narrow minus best heavy at same place
    hmax = np.maximum.reduce([th[h] for h in HEAVY])
    for l in LIGHT:
        pair.append(float(np.max(th[l] - hmax)) / norm)
    return np.concatenate([np.concatenate(feats), summ, pair]).astype(np.float32)


class GelModel:
    def __init__(self, clf, labels):
        self.clf, self.labels = clf, labels

    def predict(self, img_bgr) -> tuple[str, float, dict]:
        x = extract_features(img_bgr)[None, :]
        proba = self.clf.predict_proba(x)[0]
        order = np.argsort(-proba)
        top = {str(self.clf.classes_[i]): round(float(proba[i]), 3) for i in order[:3]}
        return str(self.clf.classes_[order[0]]), float(proba[order[0]]), top

    def save(self, path=DEFAULT_MODEL):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({"clf": self.clf, "labels": self.labels, "bins": BINS}, path)

    @classmethod
    def load(cls, path=DEFAULT_MODEL) -> Optional["GelModel"]:
        if not os.path.exists(path):
            return None
        try:
            d = joblib.load(path)
        except Exception as e:      # e.g. model saved with another scikit-learn version
            print(f"[model] could not load {path}: {e} - using rule-based analysis")
            return None
        return cls(d["clf"], d["labels"])
