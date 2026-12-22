"""Does a picture look like an IFE sample at all?

The classifier always answers, and a blank or unrelated picture tends to come out
as a confident "Negative". This check compares the coarse layout of a sample with
the layouts seen in development data: a small grey thumbnail is rebuilt from the
main components of known samples, and a large error means "unlike any of them".
It judges the layout only, not the diagnosis. Fitted by training/lanenet/scripts/fit_input_check.py.
"""
from __future__ import annotations
import cv2
import numpy as np
from .paths import WEIGHTS

PATH = WEIGHTS / "input_check.npz"
COMPONENTS = 20


def thumbnail(crop_u8: np.ndarray) -> np.ndarray:
    """CROP_H x CROP_W x 3 -> 481 values: stain density on a 24 x 20 grid with brightness and
    contrast removed, then the contrast itself (a blank picture has none)."""
    o = -np.log((crop_u8.astype(np.float32).mean(-1) + 8) / 263)
    o = cv2.resize(o, (24, 20), interpolation=cv2.INTER_AREA).ravel()
    o = o - np.median(o)
    return np.append(o / (o.std() + .02), o.std())


def fit(thumbs: np.ndarray):
    thumbs = thumbs[:, :-1]; mean = thumbs.mean(0)
    return mean, np.linalg.svd(thumbs - mean, full_matrices=False)[2][:COMPONENTS]


def error(thumbs, mean, comps):
    z = np.atleast_2d(thumbs)[:, :-1] - mean
    return np.sqrt(((z - z @ comps.T @ comps) ** 2).mean(1))


class InputCheck:
    """One reference per data source (gels, strips); fitting either one is enough."""

    def __init__(self, path=PATH):
        with np.load(path) as f:
            self.refs = [(f[f"mean{k}"], f[f"comps{k}"], float(f[f"limit{k}"])) for k in range(int(f["n"]))]; self.faintest = float(f["faintest"])

    def score(self, thumbs) -> np.ndarray:
        """Error relative to the limit, for the closest source: above 1 = unlike any known sample."""
        e = np.min([error(thumbs, m, c) / t for m, c, t in self.refs], axis=0)
        return np.where(np.atleast_2d(thumbs)[:, -1] < self.faintest, np.inf, e)

    def __call__(self, crops) -> np.ndarray:
        """True for each crop that looks like an IFE sample."""
        return self.score(np.stack([thumbnail(c) for c in crops])) <= 1
