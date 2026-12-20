"""
Split a test-set sheet (one photo, several samples) into single-sample images.

A sheet holds `rows x cols` samples (default 3 x 3 = 9). Each sample is one
immunofixation pattern (SP, G, A, M, K, L). The split:
  1. finds the stained area of the sheet (ignores the white page around it)
  2. for every expected boundary between samples, searches near the equal
     division for the emptiest row/column (the gap between two samples) -
     so a slightly uneven layout or a tilted photo is still cut correctly
  3. returns each cell (with a small margin) and its box on the sheet
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import uniform_filter1d

from gel_analyzer import stain_map

LAYOUTS = {"3x3": (3, 3), "1x9": (1, 9), "9x1": (9, 1), "2x5": (2, 5), "1x1": (1, 1)}


def _content_range(profile: np.ndarray, thr: float) -> tuple[int, int]:
    idx = np.where(profile > thr)[0]
    if len(idx) == 0:
        return 0, len(profile)
    return int(idx[0]), int(idx[-1]) + 1


def _cuts(profile: np.ndarray, start: int, end: int, n: int) -> list[int]:
    """n parts between start and end: boundary = emptiest point near the equal split."""
    if n == 1:
        return [start, end]
    length = end - start
    cell = length / n
    smooth = uniform_filter1d(profile.astype(float), max(3, int(cell * 0.12)))
    cuts = [start]
    for k in range(1, n):
        guess = start + k * cell
        lo = int(max(cuts[-1] + cell * 0.5, guess - cell * 0.3))
        hi = int(min(end - 1, guess + cell * 0.3))
        if hi <= lo:
            cuts.append(int(guess))
            continue
        cuts.append(lo + int(np.argmin(smooth[lo:hi])))
    cuts.append(end)
    return cuts


def split_sheet(img_bgr: np.ndarray, rows: int = 3, cols: int = 3, margin: float = 0.02):
    """Returns a list of dicts: position (1..rows*cols, row by row), box (x0,y0,x1,y1), image."""
    stain = stain_map(img_bgr)
    H, W = stain.shape
    row_prof = np.percentile(stain, 75, axis=1)
    col_prof = np.percentile(stain, 75, axis=0)
    thr_r = max(4.0, 0.25 * float(np.percentile(row_prof, 90)))
    thr_c = max(4.0, 0.25 * float(np.percentile(col_prof, 90)))
    y0, y1 = _content_range(uniform_filter1d(row_prof, 5), thr_r)
    x0, x1 = _content_range(uniform_filter1d(col_prof, 5), thr_c)
    # include the printed lane labels just above the stained area of each cell
    pad_top = int(0.14 * (y1 - y0) / rows)
    y0 = max(0, y0 - pad_top)

    ys = _cuts(row_prof, y0, y1, rows)
    out, pos = [], 1
    for r in range(rows):
        ya, yb = ys[r], ys[r + 1]
        band_cols = np.percentile(stain[ya:yb], 75, axis=0)     # columns of THIS row only
        xs = _cuts(band_cols, x0, x1, cols)
        for c in range(cols):
            xa, xb = xs[c], xs[c + 1]
            my, mx = int(margin * (yb - ya)), int(margin * (xb - xa))
            box = (max(0, xa - mx), max(0, ya - my), min(W, xb + mx), min(H, yb + my))
            out.append({"position": pos, "row": r + 1, "col": c + 1, "box": box,
                        "image": img_bgr[box[1]:box[3], box[0]:box[2]].copy()})
            pos += 1
    return out


def draw_split(img_bgr: np.ndarray, cells, highlight: int | None = None) -> np.ndarray:
    """Sheet with numbered boxes, for checking the split."""
    out = img_bgr.copy()
    t = max(2, int(min(out.shape[:2]) / 300))
    for c in cells:
        x0, y0, x1, y1 = c["box"]
        col = (0, 90, 255) if c["position"] == highlight else (214, 95, 75)
        cv2.rectangle(out, (x0, y0), (x1, y1), col, t + (2 if c["position"] == highlight else 0))
        s = max(0.8, (x1 - x0) / 220)
        cv2.putText(out, str(c["position"]), (x0 + 8, y0 + int(34 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                    s, col, max(2, int(2 * s)), cv2.LINE_AA)
    return out
