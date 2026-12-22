"""
The gel classifier: one sample (lanes ELP, G, A, M, κ, λ) -> diagnosis.

Trained on IFE_train: 400 PHOTOS of 9 IF sheets (3,600 samples; rotation, uneven light,
glare, dust, exposure 0.5-2.0, three photo qualities). Built step by step - every step,
rule and result in training/ife_photos/README.md. Tested ONCE on 100 separate photos
(900 samples): sensitivity 99.7%, specificity 99.6%, PPV 100%, accuracy on answered 99.4%.

A sample is the gel area between the corner marks, 420 x 225 px (cut by sheet.split_if9).
89 readable numbers per sample, all relative to the ELP lane of the same sample:
  * stain = blue minus green (grey print, grey/green photo tint -> 0)
  * narrow top-hat (17 rows): sharp bands; wide top-hat (35 rows) + edge steepness: thick bands
  * "same height" heavy (G/A/M) + light (κ/λ) pairs, κ/λ balance
  * clone features: bands per lane, pairs, heights, light bands with no heavy partner
Classifier: standardised features + logistic regression (C=0.01).

Decision (thresholds chosen by cross-validation on the training photos only):
  * negative       if P(negative) >= 0.9
  * the best type  if its probability >= 0.3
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
FEATURE_VERSION = "ife-photo-1"

T_HEALTHY = 0.9      # step 7
T_TYPE = 0.3
HEADER = 24          # strip with the lane letters that the app adds above each sample (not measured)

# dataset answers -> labels used by the app
DATASET_CLASSES = {"Negative": "negative", "IgG-κ": "G-K", "IgG-λ": "G-L", "IgA-κ": "A-K", "IgA-λ": "A-L",
                   "IgM-κ": "M-K", "IgM-λ": "M-L", "Free κ": "free-K", "Free λ": "free-L"}


def dataset_label(answer: str) -> str:
    """Any combination (Biclonal, Triclonal, "+ Free") is one class: biclonal."""
    return DATASET_CLASSES.get(answer.strip(), "biclonal")


# --------------------------------------------------------------------------- #
# measuring a sample (identical to training/ife_photos/code/features3.py)
# --------------------------------------------------------------------------- #
W, H = 420, 225
LANES = {"ELP": (18, 63), "G": (86, 131), "A": (154, 198), "M": (223, 265), "K": (289, 334), "L": (357, 402)}
NAMES = list(LANES)
TOPHAT = 17          # rows: wider than a sharp band, narrower than a smear (chosen on train: step 3)
NEAR = 9             # rows: bands closer than this are "at the same height"
STRONG = 0.25        # sharp band: top-hat >= 25% of the ELP lane's strongest band (chosen on train: step 3)
PROM = 0.04
TOPHAT_WIDE = 35     # second, wider filter: keeps THICK bands (dense bands, doublets) that the narrow one shaves off


TILE_W, TILE_H = W, H


def _has_header(img) -> bool:
    return img.shape[:2] == (H + HEADER, W)


def _tile(img):
    if _has_header(img):
        return img[HEADER:]
    if img.shape[:2] != (H, W):
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    return img


def cut(photo, M, quad_ref):
    """quad_ref: 4 corners in the reference sheet; M: reference -> photo (2x3)."""
    q = cv2.transform(np.float32(quad_ref)[None], M)[0]
    T = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
    return cv2.warpPerspective(photo, T, (W, H), flags=cv2.INTER_AREA)


def stain(s):
    """Violet stain = blue minus green, minus the local paper level (grey or green tint -> 0)."""
    s = _tile(s).astype(np.float32)
    v = s[..., 0] - s[..., 1]
    v = cv2.medianBlur(v, 3)
    return np.clip(v - np.percentile(v, 15), 0, None)


EMPTY_ELP = 15.0     # ELP lane strength: real samples >= 25 (1st pct 38), empty places on a sheet <= 9


def has_sample(s) -> bool:
    """Was a sample run in this place of the sheet? Every sample has an ELP lane with sharp
    bands; an empty place is bare gel."""
    v = stain(s)
    x0, x1 = LANES["ELP"]; q = (x1 - x0) // 4
    p = uniform_filter1d(v[:, x0 + q:x1 - q].mean(1), 3)
    return float((p - grey_opening(p, size=TOPHAT)).max()) >= EMPTY_ELP


def profiles(s):
    v = stain(s)
    p = []
    for n in NAMES:
        x0, x1 = LANES[n]; q = (x1 - x0) // 4
        p.append(uniform_filter1d(v[:, x0 + q:x1 - q].mean(1), 3))
    p = np.array(p)
    th = p - grey_opening(p, size=(1, TOPHAT))
    ref = th[0].max() + 1e-3                     # ELP strongest sharp band
    return p / ref, th / ref


def peaks(th):
    out = {}
    for i, n in enumerate(NAMES[1:], 1):
        idx, _ = find_peaks(th[i], prominence=PROM, distance=7)
        out[n] = [(int(j), float(th[i][j])) for j in idx if th[i][j] >= STRONG]
    return out


def clone_features(th):
    pk = peaks(th)
    out = []
    for n in NAMES[1:]:
        q = sorted(pk[n], key=lambda t: -t[1]); h = [t[1] for t in q] + [0.0, 0.0, 0.0]
        out += [len(q), h[0], h[1], h[2], abs(q[0][0] - q[1][0]) if len(q) > 1 else 0]
    pairs = [(hv, lt, y1, min(a, b)) for hv in "GAM" for lt in "KL"
             for y1, a in pk[hv] for y2, b in pk[lt] if abs(y1 - y2) <= NEAR]
    heights = {round(p[2] / NEAR) for p in pairs}
    st = sorted([p[3] for p in pairs], reverse=True) + [0.0, 0.0, 0.0]
    light = [(y, h) for n in "KL" for y, h in pk[n]]
    heavy = [(y, h) for n in "GAM" for y, h in pk[n]]
    lone_l = [h for y, h in light if not any(abs(y - y2) <= NEAR for y2, _ in heavy)]
    lone_h = [h for y, h in heavy if not any(abs(y - y2) <= NEAR for y2, _ in light)]
    out += [len(pairs), len(heights), len({p[0] for p in pairs}), len({p[1] for p in pairs}), st[0], st[1], st[2],
            len(lone_l), max(lone_l, default=0.0), len(lone_h), max(lone_h, default=0.0),
            sum(1 for n in "GAM" if pk[n]), sum(1 for n in "KL" if pk[n]), sum(len(v) for v in pk.values())]
    return np.array(out, np.float32)


def wide(s):
    """Wide top-hat and edge steepness per lane, both relative to the ELP lane."""
    v = stain(s)
    p = []
    for n in NAMES:
        x0, x1 = LANES[n]; q = (x1 - x0) // 4
        p.append(uniform_filter1d(v[:, x0 + q:x1 - q].mean(1), 3))
    p = np.array(p)
    narrow = p - grey_opening(p, size=(1, TOPHAT))
    ref = narrow[0].max() + 1e-3
    thw = (p - grey_opening(p, size=(1, TOPHAT_WIDE))) / ref
    g = np.abs(np.diff(p, axis=1))
    edge = g / (g[0].max() + 1e-3)
    return thw, edge


def extract_features(s):
    p, th = profiles(s)
    thw, edge = wide(s)
    sw = np.array([np.max(np.minimum(thw[1 + i], thw[4 + j])) for i in range(3) for j in range(2)])
    hv, lt = th[1:4], th[4:6]
    same = np.array([np.max(np.minimum(hv[i], lt[j])) for i in range(3) for j in range(2)])
    f = [same, th.max(1), p.max(1), p.mean(1), th[1:].max(1) / (p[1:].max(1) + 1e-3),
         np.array([th[4].max() - th[5].max(), th[1:4].max() - th[4:6].max(), p[4].mean() - p[5].mean()]),
         clone_features(th), thw.max(1), edge.max(1), sw]
    return np.concatenate([np.ravel(x) for x in f]).astype(np.float32)


def feature_names():
    pairs = [f"{h}+{l}" for h in "GAM" for l in "KL"]
    out = [f"sameheight_{x}" for x in pairs]
    for k in ("narrow_max", "profile_max", "profile_mean"):
        out += [f"{k}_{n}" for n in NAMES]
    out += [f"narrow_vs_total_{n}" for n in NAMES[1:]]
    out += ["K_minus_L_narrow", "heavy_minus_light_narrow", "K_minus_L_smear"]
    for n in NAMES[1:]:
        out += [f"bands_{n}", f"band1_{n}", f"band2_{n}", f"band3_{n}", f"band_gap_{n}"]
    return out + ["pairs", "pair_heights", "pair_heavy_lanes", "pair_light_lanes", "pair1", "pair2", "pair3",
                  "lone_light_n", "lone_light_max", "lone_heavy_n", "lone_heavy_max",
                  "heavy_lanes_banded", "light_lanes_banded", "bands_total"] + \
        [f"wide_max_{n}" for n in NAMES] + [f"edge_max_{n}" for n in NAMES] + [f"sameheight_wide_{x}" for x in pairs]


def make_classifier():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=5000))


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


def _pairs(pk):
    """Heavy+light bands at the same height: [(heavy, light, row, strength)], strongest first."""
    pairs = [(hv, lt, (y1 + y2) // 2, min(a, b)) for hv in "GAM" for lt in "KL"
             for y1, a in pk[hv] for y2, b in pk[lt] if abs(y1 - y2) <= NEAR]
    return sorted(pairs, key=lambda p: -p[3])


def _box(row, lanes, head, half=10):
    x0 = min(LANES[n][0] for n in lanes) - 3
    x1 = max(LANES[n][1] for n in lanes) + 3
    h = H + head
    return {"x0": round(x0 / W, 4), "x1": round(x1 / W, 4),
            "y0": round((head + max(0, row - half)) / h, 4), "y1": round((head + min(H, row + half)) / h, 4)}


def _strongest(th, thw, lanes):
    """Row of the strongest band in these lanes (narrow filter, or wide one for a thick band)."""
    idx = [NAMES.index(n) for n in lanes]
    sig = th[idx].sum(0)
    if sig.max() < STRONG * len(idx) / 2:
        sig = thw[idx].sum(0)
    return int(np.argmax(sig))


def band_mark(img_bgr: np.ndarray, label: str) -> Optional[dict]:
    """The model's band(s) as fractions of the picture {x0, x1, y0, y1, more: [...]}."""
    if label in ("negative", "review", "") or ("-" not in label and label != "biclonal"):
        return None
    head = HEADER if _has_header(img_bgr) else 0
    _, th = profiles(img_bgr)
    thw, _ = wide(img_bgr)
    pk = peaks(th)
    if label == "biclonal":
        boxes, rows = [], []
        for p in _pairs(pk):                               # one mark per height with a heavy+light pair
            if all(abs(p[2] - r) > NEAR for r in rows):
                rows.append(p[2]); boxes.append(_box(p[2], ["G", "L"], head))
        heavy = [y for n in "GAM" for y, _ in pk[n]]
        for n in "KL":                                     # + a light band with no heavy partner (free light chain)
            for y, _ in pk[n]:
                if not any(abs(y - y2) <= NEAR for y2 in heavy) and all(abs(y - r) > NEAR for r in rows):
                    rows.append(y); boxes.append(_box(y, [n], head))
        if not boxes:
            return None
        b = boxes[0]
        if len(boxes) > 1:
            b["more"] = boxes[1:]
        return b
    heavy, light = label.split("-")
    lanes = [n for n in (heavy, light) if n in LANES]
    row = _strongest(th, thw, lanes)
    return _box(row, lanes if heavy == "free" else ["G", "L"], head)


def explain(img_bgr: np.ndarray, label: str, top: dict) -> list[str]:
    _, th = profiles(img_bgr)
    thw, _ = wide(img_bgr)
    pk = peaks(th)
    strong = {n: float(max(th[NAMES.index(n)].max(), thw[NAMES.index(n)].max() * 0.5)) for n in "GAMKL"}
    ranked = sorted(strong, key=strong.get, reverse=True)
    out = []
    if label == "negative":
        out.append("No band stands out of the smear in G, A, M, κ or λ.")
    elif label == "review":
        out.append("Inconclusive: the model is not sure enough of any answer - the reader decides.")
        out.append("Most likely: " + ", ".join(f"{LABEL_TEXT.get(k, k)} {v:.0%}" for k, v in top.items()) + ".")
    elif label == "biclonal":
        seen = sorted({f"{LANE_TEXT[h]} + {LANE_TEXT[l]}" for h, l, _, _ in _pairs(pk)})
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
            out.append(f"Band in {LANE_TEXT[heavy]} and {LANE_TEXT[light]} at the same height.")
        else:
            out.append(f"Band in {LANE_TEXT[light]} without a matching heavy chain (G, A or M).")
    out.append("Strongest bands (relative to the ELP lane): " +
               ", ".join(f"{LANE_TEXT[n]} {strong[n]:.2f}" for n in ranked[:3]) + ".")
    return out


def draw(img_bgr: np.ndarray, label: str) -> np.ndarray:
    """The sample picture with the lanes used by the model and its band(s)."""
    out = img_bgr.copy()
    h, w = out.shape[:2]
    sx = w / W
    head = HEADER if _has_header(img_bgr) else 0
    for n, (x0, x1) in LANES.items():
        cv2.rectangle(out, (int(x0 * sx), head), (int(x1 * sx), h - 1), (170, 170, 170), 1)
    b = band_mark(img_bgr, label)
    for x in ([b] + b.get("more", [])) if b else []:
        cv2.rectangle(out, (int(x["x0"] * w), int(x["y0"] * h)), (int(x["x1"] * w), int(x["y1"] * h)), (107, 0, 211), 2)
    return out
