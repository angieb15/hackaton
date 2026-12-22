"""Second data source ("strips"): 4,321 single-sample 128x128 images.

Origin: simulated dataset released with 'Deep Collocative Learning for IFE'
(IEEE TMI 2021) because the patient scans could not be shared. They imitate real
scans closely but are synthetic, and their background artefacts correlate with
the class - see `counterfactuals`, which measures reliance on those artefacts.

Images are mapped to the same canonical crop as the 9-sample gels: flipped so
that albumin is on top, lanes aligned, printed lane letters cut off.
"""
from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np
from . import geometry as geo
from .labels import PATTERNS

CLASSES = ["Negative"] + PATTERNS                                   # label 0..8; matches the authors' count table
LANE_PX = np.array([8, 30, 52, 73, 95, 116])                        # lane centres in the 128 px image
YY_A, YY_B = 0.6147, 2.2                                            # YY1/YY2 units -> image row (fitted)
ALB_ROW, V_SCALE, HEADER = 116, 2.16, 23                            # albumin row, rows per pixel, end of letters
_cx = (geo.LANE_X * geo.CELL_W + geo.MARGIN) * geo.X_SCALE
_sx, _ox = np.polyfit(_cx, LANE_PX, 1)
ALB_CROP = 40


def to_canonical(im: np.ndarray) -> np.ndarray:
    """128x128x3 (any size, same framing) -> uint8 CROP_H x CROP_W x 3."""
    im = cv2.resize(im, (128, 128), interpolation=cv2.INTER_AREA) if im.shape[:2] != (128, 128) else im
    xx, yy = np.meshgrid(np.arange(geo.CROP_W), np.arange(geo.CROP_H))
    mx = np.clip(xx * _sx + _ox, 0, 127).astype(np.float32)
    my = np.clip(ALB_ROW - (yy - ALB_CROP) / V_SCALE, HEADER, 127).astype(np.float32)
    return cv2.remap(im, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def yy_to_crop_row(yy):
    return ALB_CROP + (ALB_ROW - (np.asarray(yy) * YY_A + YY_B)) * V_SCALE


def manifest_from_csv(csv: Path) -> "pd.DataFrame":
    import pandas as pd
    d = pd.read_csv(csv).rename(columns={"MULTI-RESULT": "label"})
    d["answer"] = [CLASSES[k] for k in d.label]
    for i, p in enumerate(PATTERNS):
        d[p] = (d.label == i + 1).astype(int)
    return d.sort_values("PATH", ignore_index=True)


def counterfactuals(x, y, seed=0):
    """Does the answer follow the band, or the background?

    transplant: the clone's lanes are pasted into a random negative -> same label.
    erase:      the clone's lanes are replaced by those of a negative -> Negative.
    x: uint8 torch N,3,H,W; returns (transplanted, y), (erased, zeros)."""
    import torch
    from .augment import SEGMENTS, background, occupied
    pos, neg = torch.nonzero(y.any(1))[:, 0], torch.nonzero(~y.bool().any(1))[:, 0]
    host = neg[torch.from_numpy(np.random.default_rng(seed).integers(0, len(neg), len(pos)))]
    f = x.float() / 255; bg = background(f); occ = occupied(y)
    a, b = f[host].clone(), f[pos].clone()
    for k, (l, r) in enumerate(SEGMENTS):
        on = occ[pos, k][:, None, None, None]
        a[..., l:r] = torch.where(on, f[pos][..., l:r] / bg[pos] * bg[host], a[..., l:r])
        b[..., l:r] = torch.where(on, f[host][..., l:r] / bg[host] * bg[pos], b[..., l:r])
    u8 = lambda t: (t.clamp(0, 1) * 255).round().byte()
    return (u8(a), y[pos]), (u8(b), torch.zeros_like(y[pos]))
