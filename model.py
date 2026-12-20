"""
The gel classifier: one sample picture (SP, G, A, M, κ, λ) -> diagnosis.

Trained on the IFE gel9 dataset (real IFE gels, 9 per sheet). A sample picture is
the whole gel of one patient, with the lane letters on top and the albumin strip
at the bottom. Both are cut away before anything is measured: in the dataset they
give the class away without showing a band.

Features (per lane, from top to bottom of the gel area):
  * stain profile    - how dark the lane is at each height
  * top-hat profile  - only the NARROW bands that stand out of the smear
  * heavy/light co-location - is there a narrow band at the SAME height in a heavy
    lane (G/A/M) and a light lane (κ/λ)? That is what a human looks for.
Classifier: standardised features + logistic regression (scikit-learn): small,
fast, runs anywhere without a GPU.

Decision: "negative" only when the model is quite sure (P(negative) >= 0.9).
Missing a monoclonal band is worse than a false alarm, which the reader catches.
"""
from __future__ import annotations

import os
import warnings
from typing import Optional

import cv2
import joblib
import numpy as np
from scipy.ndimage import grey_opening, uniform_filter1d

_RES = getattr(__import__("sys"), "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = os.path.join(_RES, "models", "ife_model.joblib")
FEATURE_VERSION = "ife-lanes-2"

# geometry of one sample picture (pixels at 600 DPI)
TILE_W, TILE_H = 530, 674
ROW0, ROW1 = 116, 528            # gel rows kept: no letters on top, no albumin strip below
LANES = {"SP": (0, 74), "G": (84, 163), "A": (172, 251), "M": (263, 342),
         "K": (352, 431), "L": (442, 521)}
NAMES = list(LANES)
BINS = 64
NEG_THRESHOLD = 0.9              # chosen by cross-validation on the training set only

# dataset class names -> labels used by the app
DATASET_CLASSES = {"Non-M": "negative", "IgG-kappa": "G-K", "IgG-lambda": "G-L",
                   "IgA-kappa": "A-K", "IgA-lambda": "A-L", "IgM-kappa": "M-K",
                   "IgM-lambda": "M-L", "kappa": "free-K", "lambda": "free-L"}
DATASET_IDS = ["Non-M", "IgG-kappa", "IgG-lambda", "IgA-kappa", "IgA-lambda",
               "IgM-kappa", "IgM-lambda", "kappa", "lambda"]       # label numbers 0..8


# --------------------------------------------------------------------------- #
# measuring a sample picture
# --------------------------------------------------------------------------- #
def _stain(img_bgr: np.ndarray) -> np.ndarray:
    t = cv2.resize(img_bgr, (TILE_W, TILE_H), interpolation=cv2.INTER_AREA)
    t = t[ROW0:ROW1].astype(np.float32)
    s = 255.0 - t[..., 2]                       # the violet stain absorbs red light
    return np.clip(s - np.percentile(s, 10), 0, None)


def lane_profiles(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(profile, top-hat): 6 lanes x gel rows. Top-hat keeps only narrow bands."""
    s = _stain(img_bgr)
    prof = []
    for n in NAMES:
        x0, x1 = LANES[n]
        q = (x1 - x0) // 4
        prof.append(uniform_filter1d(s[:, x0 + q:x1 - q].mean(1), 5))
    p = np.array(prof)
    return p, p - grey_opening(p, size=(1, 61))


def _bins(p: np.ndarray, n: int = BINS) -> np.ndarray:
    e = np.linspace(0, p.shape[-1], n + 1).astype(int)
    return np.stack([p[..., a:b].mean(-1) for a, b in zip(e[:-1], e[1:])], -1)


def extract_features(img_bgr: np.ndarray) -> np.ndarray:
    p, th = lane_profiles(img_bgr)
    scale = p[0].max() + 1.0
    f = [_bins(p).ravel() / scale, _bins(th).ravel() / scale, _bins(p).ravel(), _bins(th).ravel()]
    hv, lt = th[1:4], th[4:6]
    co = np.array([np.max(np.minimum(hv[i], lt[j])) for i in range(3) for j in range(2)])
    f += [co, co / scale]
    f += [th.max(1), th.max(1) / scale, p.max(1), p.mean(1), th[1:].max(1) / (p[1:].max(1) + 1)]
    f += [np.array([th[4].max() - th[5].max(), (th[4].max() + 1) / (th[5].max() + 1),
                    th[1:4].max() / (th[4:6].max() + 1)])]
    return np.concatenate([np.ravel(x) for x in f]).astype(np.float32)


def make_classifier():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=5000))


def fit(clf, X, y, sample_weight=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if sample_weight is None:
            return clf.fit(X, y)
        return clf.fit(X, y, logisticregression__sample_weight=sample_weight)


# --------------------------------------------------------------------------- #
# the model
# --------------------------------------------------------------------------- #
class LinearProba:
    """The trained scaler + logistic regression as plain numbers, so a saved model
    loads with any scikit-learn version (or none)."""
    def __init__(self, mean, scale, coef, intercept, classes):
        self.mean, self.scale = np.asarray(mean, np.float64), np.asarray(scale, np.float64)
        self.coef, self.intercept = np.asarray(coef, np.float64), np.asarray(intercept, np.float64)
        self.classes_ = np.asarray(classes).astype(str)

    @classmethod
    def from_pipeline(cls, pipe):
        sc, lr = pipe.named_steps["standardscaler"], pipe.named_steps["logisticregression"]
        return cls(sc.mean_, sc.scale_, lr.coef_, lr.intercept_, lr.classes_)

    def predict_proba(self, X):
        z = ((np.asarray(X, np.float64) - self.mean) / self.scale) @ self.coef.T + self.intercept
        z -= z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]

    def state(self):
        # plain Python lists: no numpy / scikit-learn objects inside the saved file
        return {k: getattr(self, k).tolist() for k in ("mean", "scale", "coef", "intercept")} | \
            {"classes": [str(c) for c in self.classes_]}


class GelModel:
    def __init__(self, clf, labels, neg_threshold: float = NEG_THRESHOLD):
        if hasattr(clf, "named_steps"):
            clf = LinearProba.from_pipeline(clf)
        self.clf, self.labels, self.neg_threshold = clf, labels, neg_threshold

    def _decide(self, P: np.ndarray) -> np.ndarray:
        classes = [str(c) for c in self.clf.classes_]
        if "negative" not in classes:
            return np.array(classes)[P.argmax(1)]
        k = classes.index("negative")
        others = P.copy(); others[:, k] = -1
        best_pos = np.array(classes)[others.argmax(1)]
        return np.where(P[:, k] >= self.neg_threshold, "negative", best_pos)

    def predict_X(self, X: np.ndarray) -> np.ndarray:
        """Labels for a feature matrix (used to compare model versions)."""
        return self._decide(self.clf.predict_proba(X))

    def predict(self, img_bgr) -> tuple[str, float, dict]:
        P = self.clf.predict_proba(extract_features(img_bgr)[None, :])
        label = str(self._decide(P)[0])
        classes = [str(c) for c in self.clf.classes_]
        order = np.argsort(-P[0])
        top = {classes[i]: round(float(P[0][i]), 3) for i in order[:3]}
        return label, float(P[0][classes.index(label)]), top

    def save(self, path=DEFAULT_MODEL):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({"linear": self.clf.state(), "labels": list(self.labels),
                     "neg_threshold": self.neg_threshold, "features": FEATURE_VERSION}, path)

    @classmethod
    def load(cls, path=DEFAULT_MODEL) -> Optional["GelModel"]:
        if not os.path.exists(path):
            return None
        try:
            d = joblib.load(path)
        except Exception as e:      # e.g. model saved with another scikit-learn version
            print(f"[model] could not load {path}: {e} - using rule-based analysis")
            return None
        if d.get("features") != FEATURE_VERSION:
            print(f"[model] {path} was made for other features - ignored")
            return None
        return cls(LinearProba(**d["linear"]), d["labels"], d.get("neg_threshold", NEG_THRESHOLD))


# --------------------------------------------------------------------------- #
# where is the band, and why - for the screen
# --------------------------------------------------------------------------- #
LANE_TEXT = {"G": "G", "A": "A", "M": "M", "K": "κ", "L": "λ"}


def band_mark(img_bgr: np.ndarray, label: str) -> Optional[dict]:
    """The model's band as fractions of the picture {x0, x1, y0, y1}: the height
    where the lanes of the answer share their strongest narrow band."""
    if label in ("negative", "review") or "-" not in label:
        return None
    heavy, light = label.split("-")
    lanes = [n for n in (heavy, light) if n in LANES]
    _, th = lane_profiles(img_bgr)
    sig = sum(th[NAMES.index(n)] for n in lanes)
    i = int(np.argmax(sig))
    peak = sig[i]
    if peak <= 0:
        return None
    above = np.where(sig < peak / 2)[0]
    top = above[above < i].max() + 1 if (above < i).any() else 0
    bot = above[above > i].min() - 1 if (above > i).any() else len(sig) - 1
    top, bot = max(top, i - 45), min(bot, i + 45)
    y0, y1 = (ROW0 + top - 4) / TILE_H, (ROW0 + bot + 4) / TILE_H
    return {"x0": round(LANES["G"][0] / TILE_W, 4), "x1": round(LANES["L"][1] / TILE_W, 4),
            "y0": round(y0, 4), "y1": round(y1, 4)}


def explain(img_bgr: np.ndarray, label: str, top: dict) -> list[str]:
    _, th = lane_profiles(img_bgr)
    strong = {n: float(th[NAMES.index(n)].max()) for n in ("G", "A", "M", "K", "L")}
    ranked = sorted(strong, key=strong.get, reverse=True)
    out = []
    if label == "negative":
        out.append("No narrow band stands out of the smear in G, A, M, κ or λ.")
    else:
        heavy, light = label.split("-")
        if heavy in LANES:
            out.append(f"Narrow band in {LANE_TEXT[heavy]} and {LANE_TEXT[light]} at the same height.")
        else:
            out.append(f"Narrow band in {LANE_TEXT[light]} without a matching heavy chain (G, A or M).")
    out.append("Strongest narrow bands: " + ", ".join(f"{LANE_TEXT[n]} {strong[n]:.0f}" for n in ranked[:3]) + ".")
    return out


def draw(img_bgr: np.ndarray, label: str) -> np.ndarray:
    """The sample picture with the lanes used by the model and its band."""
    out = img_bgr.copy()
    h, w = out.shape[:2]
    sx, sy = w / TILE_W, h / TILE_H
    for n, (x0, x1) in LANES.items():
        cv2.rectangle(out, (int(x0 * sx), int(ROW0 * sy)), (int(x1 * sx), int(ROW1 * sy)), (170, 170, 170), 1)
    b = band_mark(img_bgr, label)
    if b:
        cv2.rectangle(out, (int(b["x0"] * w), int(b["y0"] * h)), (int(b["x1"] * w), int(b["y1"] * h)), (107, 0, 211), 2)
    return out
