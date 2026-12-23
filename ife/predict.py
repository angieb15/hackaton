"""Photo -> answers, with an explicit 'refer to a human' flag.

Reader.read() reads a 9-sample gel photo, Reader.read_strips() single samples. Both return
one dict per sample. The station calls them through model.py; from a terminal: python analyze.py photo.jpg
"""
from __future__ import annotations
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from . import geometry as geo
from .augment import OUT_H, plain
from .input_check import InputCheck
from .labels import PATTERNS, decode
from .locator import Locator
from .model import build
from .paths import WEIGHTS

FINAL = WEIGHTS                      # ensemble members + config.json
POSITIVE_FROM = json.loads((WEIGHTS / "config.json").read_text()).get("positive_from", .75)   # "a band is there" from this score
NOT_IFE = "does not look like an IFE sample"


def device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")


class Classifier:
    """Average of several networks; disagreement and doubt both lower confidence."""

    def __init__(self, paths, dev="cpu"):
        self.dev, self.nets = dev, []
        for p in paths:
            ck = torch.load(p, map_location="cpu", weights_only=True)
            m = build(ck["model"]); m.load_state_dict(ck["state"]); self.nets.append(m.to(dev).eval())

    @classmethod
    def of(cls, nets, dev="cpu"):
        """Wrap networks that are already loaded."""
        c = cls([], dev); c.nets = list(nets)
        return c

    @torch.no_grad()
    def __call__(self, crops_u8: np.ndarray, bs=64):
        """uint8 N,H,W,3 -> member probabilities (M,N,8), band row per pattern (N,8) in crop pixels."""
        P, R = [], []
        for i in range(0, len(crops_u8), bs):
            x = plain(torch.from_numpy(np.ascontiguousarray(crops_u8[i:i + bs])).permute(0, 3, 1, 2).to(self.dev))
            o = [m(x) for m in self.nets]
            P.append(torch.stack([torch.sigmoid(a) for a, _ in o]).cpu())
            rows = [r for _, r in o if r is not None]
            if rows:
                r = torch.stack(rows).mean(0)
                R.append(((r.argmax(-1) + .5) * OUT_H / r.shape[-1] - .5 + (geo.CROP_H - OUT_H) / 2).cpu())
        return torch.cat(P, 1).numpy(), (torch.cat(R).numpy() if R else None)


def sureness(p, positive_from=POSITIVE_FROM):
    """How sure each score is: 0 = a coin flip, 0.5 = just enough to answer, 1 = certain.

    The two sides are not alike: "there is a band" is said from `positive_from` (0.70), "there is none" only
    up to 0.25, because a band that is wrongly denied is the dangerous mistake."""
    p = np.asarray(p, dtype=float)
    yes = np.where(p < positive_from, (p - .5) / (positive_from - .5) / 2, .5 + (p - positive_from) / (1 - positive_from) / 2)
    return np.where(p >= .5, yes, (.5 - p) * 2)


def confidence(member_probs):
    """The least sure of the 8 patterns decides for the sample.

    Uses the averaged probability: members that disagree pull it towards 0.5."""
    return sureness(member_probs.mean(0)).min(axis=1)


class Reader:
    def __init__(self, folder=FINAL, dev="cpu"):
        cfg = json.loads((Path(folder) / "config.json").read_text())
        self.clf = Classifier(sorted(Path(folder).glob("member*.pt")), dev)
        self.loc, self.tau = Locator(dev=dev), cfg["refer_below"]
        self.max_res, self.min_marks = cfg["max_residual_px"], cfg["min_marks"]
        self.looks_right = InputCheck()

    def find_gel(self, photo_rgb):
        """The photo turned the right way up if it shows a 9-sample gel, otherwise None."""
        for turns in (0, 2, 1, 3):
            im = np.ascontiguousarray(np.rot90(photo_rgb, turns)); H, q = self.loc(im)
            if H is not None and q["marks"] >= self.min_marks:
                return im
        return None

    def read(self, photo_rgb, name="photo"):
        H, q = self.loc(photo_rgb)
        if H is None:
            return [dict(image=name, sample=s, answer="", confidence=0., refer=True, reason="gel layout not found") for s in range(1, 10)], None
        crops = np.stack([geo.rectify(photo_rgb, H, s) for s in range(1, 10)])
        P, rows = self.clf(crops); p, c = P.mean(0), confidence(P)
        bad = q["marks"] < self.min_marks or q["residual_px"] > self.max_res * photo_rgb.shape[1] / 1800
        out = []
        for i in range(9):
            why = "unreliable gel alignment" if bad else "low confidence" if c[i] < self.tau else ""
            on = np.flatnonzero(p[i] >= .5)
            out.append(dict(image=name, sample=i + 1, answer=decode(p[i] >= .5), confidence=round(float(c[i]), 3), refer=bool(why), reason=why,
                            **{k: round(float(v), 4) for k, v in zip(PATTERNS, p[i])},
                            band_rows=";".join(f"{PATTERNS[k]}@{rows[i, k] - geo.MARGIN:.0f}" for k in on)))
        return out, H

    def read_strips(self, images_rgb, names):
        from .strips import to_canonical
        crops = np.stack([to_canonical(i) for i in images_rgb]); known = self.looks_right(crops)
        P, _ = self.clf(crops); p, c = P.mean(0), confidence(P); out = []
        for n, q, v, ok in zip(names, p, c, known):
            # the classifier would call an unrelated picture "Negative": give no answer instead
            why = NOT_IFE if not ok else "low confidence" if v < self.tau else ""
            out.append(dict(image=n, sample=1, answer=decode(q >= .5) if ok else "", confidence=round(float(v), 3) if ok else 0., refer=bool(why), reason=why,
                            **{k: round(float(x), 4) for k, x in zip(PATTERNS, q)}))
        return out


def overlay(photo, H, rows):
    """Draw answers and band positions on the photo (for quick human review)."""
    im = photo.copy()
    to = lambda p: tuple(int(v) for v in cv2.perspectiveTransform(np.float32([[p]]), H)[0, 0])
    for r in rows:
        x0, y0 = geo.cell_origin(r["sample"]); col = (200, 90, 0) if r["refer"] else (0, 120, 60)
        txt = r["answer"].replace("κ", "k").replace("λ", "l") + (" [REFER]" if r["refer"] else "")
        cv2.putText(im, txt, to((x0 + 8, y0 + 2)), cv2.FONT_HERSHEY_SIMPLEX, .55, col, 2, cv2.LINE_AA)
        for b in filter(None, r["band_rows"].split(";")):
            k, row = b.split("@"); k = PATTERNS.index(k)
            for l in [4 + k % 2] + ([1 + k // 2] if k < 6 else []):
                cx, y = x0 + geo.LANE_X[l] * geo.CELL_W, y0 + float(row)
                cv2.rectangle(im, to((cx - 31, y - 9)), to((cx + 31, y + 9)), col, 2)
    return im
