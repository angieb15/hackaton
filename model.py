"""
The gel classifier: one sample (lanes ELP, G, A, M, κ, λ) -> diagnosis.

Trained on the "9 IF" sheets (gels100: 100 sheets x 9 samples). Built step by step:
80 sheets to learn, 20 sheets locked away and used once for the final test
(see training/if9/README.md for every step and the results).

A sample is the gel area of one patient, 350 x 180 px on the reference sheet.
Features (76 numbers, all of them readable):
  * stain = blue minus green (the violet stain; grey print and lines give ~0)
  * per lane, a top-hat profile keeps only NARROW bands that stand out of the smear
  * band strength per lane, "same height" pairs of a heavy lane (G/A/M) with a
    light lane (κ/λ), κ/λ balance
  * clone features: how many separate sharp bands, at how many heights they pair,
    light-chain bands with no heavy partner ("+ free κ/λ") - for "Two clones"
Classifier: standardised features + logistic regression (C=0.01, balanced classes).

Decision (three-way, thresholds chosen by cross-validation on the train sheets):
  * negative       if P(negative) >= 0.5
  * the best type  if its probability >= 0.4
  * "review"       otherwise (Inconclusive - the reader decides)
"""
from __future__ import annotations

import os
import warnings
from typing import Optional

import cv2
import joblib
import numpy as np
from scipy.ndimage import grey_opening, uniform_filter1d
from scipy.signal import find_peaks

_RES = getattr(__import__("sys"), "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = os.path.join(_RES, "models", "ife_model.joblib")
FEATURE_VERSION = "if9-compact-1"

# geometry of one sample (gel area only), as cut by sheet.split_if9
TILE_W, TILE_H = 350, 180
LANES = {"ELP": (13, 52), "G": (72, 106), "A": (128, 162), "M": (184, 218), "K": (239, 272), "L": (295, 329)}
NAMES = list(LANES)
HEADER = 24          # strip with the lane letters that the app adds above each sample (not measured)
TOPHAT = 41          # rows: wider than a sharp band, narrower than the smear
STRONG = 30          # top-hat height of a clear sharp band
NEAR = 7             # rows: two bands closer than this are "at the same height"

T_HEALTHY = 0.5      # chosen in step 7 (cross-validation, train sheets only)
T_TYPE = 0.4

# dataset answers -> labels used by the app
DATASET_CLASSES = {"Negative": "negative", "IgG-κ": "G-K", "IgG-λ": "G-L", "IgA-κ": "A-K", "IgA-λ": "A-L",
                   "IgM-κ": "M-K", "IgM-λ": "M-L", "Free κ": "free-K", "Free λ": "free-L"}


def dataset_label(answer: str) -> str:
    """Any combination answer ("IgA-κ + Free κ", ...) is one class: biclonal."""
    return DATASET_CLASSES.get(answer.strip(), "biclonal")


# --------------------------------------------------------------------------- #
# measuring a sample
# --------------------------------------------------------------------------- #
def _has_header(img_bgr) -> bool:
    return img_bgr.shape[:2] == (TILE_H + HEADER, TILE_W)


def _tile(img_bgr: np.ndarray) -> np.ndarray:
    if _has_header(img_bgr):
        return img_bgr[HEADER:]
    if img_bgr.shape[:2] != (TILE_H, TILE_W):
        img_bgr = cv2.resize(img_bgr, (TILE_W, TILE_H), interpolation=cv2.INTER_AREA)
    return img_bgr


def lane_profiles(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(profile, top-hat): 6 lanes x 180 rows. Top-hat keeps only narrow bands."""
    t = _tile(img_bgr)
    s = t[..., 0].astype(np.float32) - t[..., 1].astype(np.float32)
    s = np.clip(s - np.percentile(s, 10), 0, None)
    p = []
    for n in NAMES:
        x0, x1 = LANES[n]
        q = (x1 - x0) // 4
        p.append(uniform_filter1d(s[:, x0 + q:x1 - q].mean(1), 3))
    p = np.array(p)
    return p, p - grey_opening(p, size=(1, TOPHAT))


def _peaks(th: np.ndarray) -> dict:
    out = {}
    for i, n in enumerate(NAMES[1:], 1):
        idx, _ = find_peaks(th[i], prominence=8, distance=6)
        out[n] = [(int(j), float(th[i][j])) for j in idx if th[i][j] >= STRONG]
    return out


def _clone_features(th: np.ndarray) -> np.ndarray:
    peaks = _peaks(th)
    out = []
    for n in NAMES[1:]:                                    # per lane: count, top-2 heights, gap
        pk = sorted(peaks[n], key=lambda t: -t[1])
        h = [t[1] for t in pk] + [0.0, 0.0]
        gap = abs(pk[0][0] - pk[1][0]) if len(pk) > 1 else 0
        out += [len(pk), h[0], h[1], gap]
    pairs = [(hv, lt, y1, min(a, b)) for hv in "GAM" for lt in "KL"
             for y1, a in peaks[hv] for y2, b in peaks[lt] if abs(y1 - y2) <= NEAR]
    heights = sorted({round(p[2] / NEAR) for p in pairs})
    strength = sorted([p[3] for p in pairs], reverse=True) + [0.0, 0.0]
    light = [(n, y, h) for n in "KL" for y, h in peaks[n]]
    heavy = [(n, y, h) for n in "GAM" for y, h in peaks[n]]
    lone_light = [h for n, y, h in light if not any(abs(y - y2) <= NEAR for _, y2, _ in heavy)]
    lone_heavy = [h for n, y, h in heavy if not any(abs(y - y2) <= NEAR for _, y2, _ in light)]
    out += [len(pairs), len(heights), len({p[0] for p in pairs}), len({p[1] for p in pairs}), strength[0], strength[1],
            len(lone_light), max(lone_light, default=0.0), len(lone_heavy), max(lone_heavy, default=0.0),
            sum(1 for n in "GAM" if peaks[n]), sum(1 for n in "KL" if peaks[n])]
    return np.array(out, dtype=np.float32)


def extract_features(img_bgr: np.ndarray) -> np.ndarray:
    """76 numbers per sample (names in feature_names())."""
    p, th = lane_profiles(img_bgr)
    sp = p[0].max() + 1.0
    heavy, light = th[1:4], th[4:6]
    same = np.array([np.max(np.minimum(heavy[i], light[j])) for i in range(3) for j in range(2)])
    f = [same, same / sp, th.max(1), th.max(1) / sp, p.max(1), p.mean(1), th[1:].max(1) / (p[1:].max(1) + 1),
         np.array([th[4].max() - th[5].max(), (th[4].max() + 1) / (th[5].max() + 1),
                   th[1:4].max() / (th[4:6].max() + 1)]),
         _clone_features(th)]
    return np.concatenate([np.ravel(x) for x in f]).astype(np.float32)


def feature_names() -> list[str]:
    pairs = [f"{h}+{l}" for h in "GAM" for l in "KL"]
    out = [f"sameheight_{x}" for x in pairs] + [f"sameheight_{x}_relSP" for x in pairs]
    for kind in ("narrow_max", "narrow_max_relSP", "profile_max", "profile_mean", "narrow_vs_total"):
        out += [f"{kind}_{n}" for n in (NAMES if kind != "narrow_vs_total" else NAMES[1:])]
    out += ["K_minus_L", "K_over_L", "heavy_over_light"]
    for n in NAMES[1:]:
        out += [f"bands_{n}", f"band1_{n}", f"band2_{n}", f"band_gap_{n}"]
    return out + ["pairs", "pair_heights", "pair_heavy_lanes", "pair_light_lanes", "pair1", "pair2",
                  "lone_light_n", "lone_light_max", "lone_heavy_n", "lone_heavy_max",
                  "heavy_lanes_banded", "light_lanes_banded"]


def make_classifier():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.01, class_weight="balanced", max_iter=5000))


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
        return {k: getattr(self, k).tolist() for k in ("mean", "scale", "coef", "intercept")} | \
            {"classes": [str(c) for c in self.classes_]}


class GelModel:
    def __init__(self, clf, labels, t_healthy: float = T_HEALTHY, t_type: float = T_TYPE):
        if hasattr(clf, "named_steps"):
            clf = LinearProba.from_pipeline(clf)
        self.clf, self.labels, self.t_healthy, self.t_type = clf, labels, t_healthy, t_type

    def _decide(self, P: np.ndarray) -> np.ndarray:
        """negative if sure enough; else the best type if sure enough; else "review"."""
        classes = np.array([str(c) for c in self.clf.classes_])
        others = P.copy()
        neg = np.zeros(len(P), bool)
        if "negative" in classes:
            k = list(classes).index("negative")
            neg = P[:, k] >= self.t_healthy
            others[:, k] = -1
        best = classes[others.argmax(1)]
        return np.where(neg, "negative", np.where(others.max(1) >= self.t_type, best, "review"))

    def predict_X(self, X: np.ndarray) -> np.ndarray:
        """Labels for a feature matrix (used to compare model versions)."""
        return self._decide(self.clf.predict_proba(X))

    def predict(self, img_bgr) -> tuple[str, float, dict]:
        P = self.clf.predict_proba(extract_features(img_bgr)[None, :])
        label = str(self._decide(P)[0])
        classes = [str(c) for c in self.clf.classes_]
        order = np.argsort(-P[0])
        top = {classes[i]: round(float(P[0][i]), 3) for i in order[:3]}
        conf = float(P[0][order[0]]) if label == "review" else float(P[0][classes.index(label)])
        return label, conf, top

    def save(self, path=DEFAULT_MODEL):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({"linear": self.clf.state(), "labels": list(self.labels), "t_healthy": self.t_healthy,
                     "t_type": self.t_type, "features": FEATURE_VERSION}, path)

    @classmethod
    def load(cls, path=DEFAULT_MODEL) -> Optional["GelModel"]:
        if not os.path.exists(path):
            return None
        try:
            d = joblib.load(path)
        except Exception as e:
            print(f"[model] could not load {path}: {e} - using rule-based analysis")
            return None
        if d.get("features") != FEATURE_VERSION:
            print(f"[model] {path} was made for other features - ignored")
            return None
        return cls(LinearProba(**d["linear"]), d["labels"], d.get("t_healthy", T_HEALTHY), d.get("t_type", T_TYPE))


# --------------------------------------------------------------------------- #
# where are the bands, and why - for the screen
# --------------------------------------------------------------------------- #
LANE_TEXT = {"G": "G", "A": "A", "M": "M", "K": "κ", "L": "λ"}
LABEL_TEXT = {"negative": "Negative", "G-K": "IgG κ", "G-L": "IgG λ", "A-K": "IgA κ", "A-L": "IgA λ",
              "M-K": "IgM κ", "M-L": "IgM λ", "free-K": "κ only", "free-L": "λ only",
              "biclonal": "More than one antibody"}


def _pairs(th):
    """Heavy+light bands at the same height: [(heavy, light, row, strength)], strongest first."""
    pk = _peaks(th)
    pairs = [(hv, lt, (y1 + y2) // 2, min(a, b)) for hv in "GAM" for lt in "KL"
             for y1, a in pk[hv] for y2, b in pk[lt] if abs(y1 - y2) <= NEAR]
    return sorted(pairs, key=lambda p: -p[3]), pk


def _box(row, lanes, head=0, half=9):
    """Fractions of the picture; head = rows of the letter strip above the gel."""
    x0 = min(LANES[n][0] for n in lanes) - 3
    x1 = max(LANES[n][1] for n in lanes) + 3
    h = TILE_H + head
    return {"x0": round(x0 / TILE_W, 4), "x1": round(x1 / TILE_W, 4),
            "y0": round((head + max(0, row - half)) / h, 4), "y1": round((head + min(TILE_H, row + half)) / h, 4)}


def band_mark(img_bgr: np.ndarray, label: str) -> Optional[dict]:
    """The model's (strongest) band as fractions of the sample picture {x0, x1, y0, y1}."""
    if label in ("negative", "review", "") or ("-" not in label and label != "biclonal"):
        return None
    _, th = lane_profiles(img_bgr)
    head = HEADER if _has_header(img_bgr) else 0
    if label == "biclonal":
        pairs, _ = _pairs(th)
        return _box(pairs[0][2], ["G", "L"], head) if pairs else None
    heavy, light = label.split("-")
    lanes = [n for n in (heavy, light) if n in LANES]
    sig = sum(th[NAMES.index(n)] for n in lanes)
    i = int(np.argmax(sig))
    if sig[i] <= 0:
        return None
    return _box(i, lanes if heavy == "free" else ["G", "L"], head)


def explain(img_bgr: np.ndarray, label: str, top: dict) -> list[str]:
    _, th = lane_profiles(img_bgr)
    strong = {n: float(th[NAMES.index(n)].max()) for n in ("G", "A", "M", "K", "L")}
    ranked = sorted(strong, key=strong.get, reverse=True)
    out = []
    if label == "negative":
        out.append("No narrow band stands out of the smear in G, A, M, κ or λ.")
    elif label == "review":
        out.append("Inconclusive: the model is not sure enough of any answer - the reader decides.")
        out.append("Most likely: " + ", ".join(f"{LABEL_TEXT.get(k, k)} {v:.0%}" for k, v in top.items()) + ".")
    elif label == "biclonal":
        pairs, pk = _pairs(th)
        seen = sorted({f"{LANE_TEXT[h]} + {LANE_TEXT[l]}" for h, l, _, _ in pairs})
        heavy = [y for n in "GAM" for y, _ in pk[n]]
        lone = sorted({LANE_TEXT[n] for n in "KL" for y, _ in pk[n] if not any(abs(y - y2) <= NEAR for y2 in heavy)})
        parts = []
        if seen:
            parts.append("bands at the same height in " + ", ".join(seen))
        if lone:
            parts.append(" and ".join(lone) + " band without a heavy chain (free light chain)")
        out.append("More than one antibody: " + ("; ".join(parts) if parts else "several separate bands") + ".")
    else:
        heavy, light = label.split("-")
        if heavy in LANES:
            out.append(f"Narrow band in {LANE_TEXT[heavy]} and {LANE_TEXT[light]} at the same height.")
        else:
            out.append(f"Narrow band in {LANE_TEXT[light]} without a matching heavy chain (G, A or M).")
    out.append("Strongest narrow bands: " + ", ".join(f"{LANE_TEXT[n]} {strong[n]:.0f}" for n in ranked[:3]) + ".")
    return out


def draw(img_bgr: np.ndarray, label: str) -> np.ndarray:
    """The sample picture with the lanes used by the model and its band(s)."""
    out = img_bgr.copy()
    h, w = out.shape[:2]
    sx = w / TILE_W
    head = HEADER if _has_header(img_bgr) else 0
    for n, (x0, x1) in LANES.items():
        cv2.rectangle(out, (int(x0 * sx), head), (int(x1 * sx), h - 1), (170, 170, 170), 1)
    boxes = []
    if label == "biclonal":
        _, th = lane_profiles(img_bgr)
        rows = []
        for p in _pairs(th)[0]:                      # one box per distinct height
            if all(abs(p[2] - r) > NEAR for r in rows):
                rows.append(p[2]); boxes.append(_box(p[2], ["G", "L"], head))
    else:
        b = band_mark(img_bgr, label)
        boxes = [b] if b else []
    for b in boxes:
        cv2.rectangle(out, (int(b["x0"] * w), int(b["y0"] * h)), (int(b["x1"] * w), int(b["y1"] * h)), (107, 0, 211), 2)
    return out
