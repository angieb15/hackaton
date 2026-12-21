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

LAYOUTS = {"if9": (3, 3), "3x3": (3, 3), "1x9": (1, 9), "9x1": (9, 1), "2x5": (2, 5), "1x1": (1, 1)}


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


def _page_color(img_bgr: np.ndarray) -> np.ndarray:
    """Colour of the empty page: median of a thin frame around the sheet."""
    h, w = img_bgr.shape[:2]
    b = max(4, int(0.01 * min(h, w)))
    frame = np.concatenate([img_bgr[:b].reshape(-1, 3), img_bgr[-b:].reshape(-1, 3),
                            img_bgr[:, :b].reshape(-1, 3), img_bgr[:, -b:].reshape(-1, 3)])
    return np.median(frame, axis=0)


# height / width of one sample picture on an IFE sheet (530 x 674 px at 600 DPI)
SAMPLE_ASPECT = 674 / 530


def tighten(img_bgr: np.ndarray, box, page=None, tol: float = 9.0, frac: float = 0.35,
            aspect: float | None = SAMPLE_ASPECT):
    """Shrink a cell box to the sample picture itself: the pixels that differ from
    the empty page colour. Keeps the box when nothing clear is found.
    The pale strip with the lane letters is close to the page colour, so the top
    edge is set from the width and the known shape of a sample picture."""
    x0, y0, x1, y1 = box
    cell = img_bgr[y0:y1, x0:x1].astype(np.float32)
    if page is None:
        page = _page_color(img_bgr)
    diff = np.abs(cell - page.astype(np.float32)).max(axis=2) > tol
    rows = uniform_filter1d(diff.mean(axis=1), 3) > frac
    cols = uniform_filter1d(diff.mean(axis=0), 3) > frac
    if rows.sum() < 0.4 * len(rows) or cols.sum() < 0.4 * len(cols):
        return box
    ry, cx = np.where(rows)[0], np.where(cols)[0]
    bx0, by0, bx1, by1 = x0 + int(cx[0]), y0 + int(ry[0]), x0 + int(cx[-1]) + 1, y0 + int(ry[-1]) + 1
    if aspect and (by1 - by0) < aspect * (bx1 - bx0):
        by0 = max(y0, int(round(by1 - aspect * (bx1 - bx0))))
    return (bx0, by0, bx1, by1)


def split_sheet(img_bgr: np.ndarray, rows: int = 3, cols: int = 3, margin: float = 0.02,
                tight: bool = True):
    """Returns a list of dicts: position (1..rows*cols, row by row), box (x0,y0,x1,y1), image."""
    stain = stain_map(img_bgr)
    H, W = stain.shape
    page = _page_color(img_bgr)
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
            if tight:
                box = tighten(img_bgr, box, page)
            out.append({"position": pos, "row": r + 1, "col": c + 1, "box": box,
                        "image": img_bgr[box[1]:box[3], box[0]:box[2]].copy()})
            pos += 1
    if tight and rows * cols > 1:
        out = _regularize(img_bgr, out, rows, cols)
    return out


def _regularize(img_bgr, cells, rows, cols):
    """Samples on a sheet sit on a regular grid: line every box up with the median
    edges of its column (left/right) and row (top/bottom), so one badly found
    edge is corrected by the others."""
    b = np.array([c["box"] for c in cells], float).reshape(rows, cols, 4)
    x0 = np.median(b[:, :, 0], axis=0); x1 = np.median(b[:, :, 2], axis=0)
    y0 = np.median(b[:, :, 1], axis=1); y1 = np.median(b[:, :, 3], axis=1)
    w = np.median(x1 - x0); h = np.median(y1 - y0)
    if SAMPLE_ASPECT and abs(h / w - SAMPLE_ASPECT) < 0.15:
        h = SAMPLE_ASPECT * w                     # the known shape of a sample picture
    # rows and columns are evenly spaced: fit a straight line through their centres
    def even(c):
        if len(c) < 3:
            return c
        i = np.arange(len(c))
        return np.polyval(np.polyfit(i, c, 1), i)
    xc, yc = even((x0 + x1) / 2), even((y0 + y1) / 2)
    x0, x1, y0, y1 = xc - w / 2, xc + w / 2, yc - h / 2, yc + h / 2
    for c in cells:
        r, k = c["row"] - 1, c["col"] - 1
        cx, cy = (x0[k] + x1[k]) / 2, (y0[r] + y1[r]) / 2
        box = (int(round(cx - w / 2)), int(round(cy - h / 2)), int(round(cx + w / 2)), int(round(cy + h / 2)))
        H, W = img_bgr.shape[:2]
        box = (max(0, box[0]), max(0, box[1]), min(W, box[2]), min(H, box[3]))
        c["box"] = box
        c["image"] = img_bgr[box[1]:box[3], box[0]:box[2]].copy()
    return cells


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


# --------------------------------------------------------------------------- #
# "9 IF" sheet: fixed print layout (3 x 3 samples, lanes ELP G A M K L),
# samples numbered from the BOTTOM row up: 7 8 9 / 4 5 6 / 1 2 3
# --------------------------------------------------------------------------- #
IF9_SIZE = (1200, 930)                   # (width, height) of the reference sheet
IF9_COL_X0 = [72, 422, 772]              # left edge of each sample column
IF9_ROW_Y0 = [195, 428, 662]             # top of the gel area in each row (top row first)
IF9_W, IF9_H = 350, 180                  # one sample (gel area only)
IF9_POS = [[7, 8, 9], [4, 5, 6], [1, 2, 3]]
IF9_LANES_X = [(13, 52), (72, 106), (128, 162), (184, 218), (239, 272), (295, 329)]


def looks_like_if9(img_bgr: np.ndarray) -> bool:
    """Landscape sheet with the proportions of the 9 IF print."""
    h, w = img_bgr.shape[:2]
    return abs((w / h) / (IF9_SIZE[0] / IF9_SIZE[1]) - 1) < 0.06


_IF9_TEMPLATE = None


def _if9_template():
    """Mean darkness per row / column of the reference sheets (printed frame, arrows, gels)."""
    global _IF9_TEMPLATE
    if _IF9_TEMPLATE is None:
        import os, sys
        res = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
        t = np.load(os.path.join(res, "models", "if9_template.npz"))
        _IF9_TEMPLATE = (t["rows"].astype(np.float32), t["cols"].astype(np.float32))
    return _IF9_TEMPLATE


def _if9_offset(ref: np.ndarray, search: int = 30) -> tuple[int, int]:
    """Small shift (dx, dy) of a scan against the reference layout, found by matching
    the darkness profile of the whole sheet (frame lines, arrows, gels)."""
    g = 255.0 - cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(np.float32)
    tr, tc = _if9_template()

    def best(p, t):
        p, t = p - p.mean(), t - t.mean()
        n = len(t)
        sc = []
        for d in range(-search, search + 1):          # scan shifted by d: p[i + d] ~ t[i]
            a, b = max(0, -d), min(n, n - d)
            sc.append(float(np.dot(p[a + d:b + d], t[a:b])) / (b - a))
        return int(np.argmax(sc)) - search
    return best(g.mean(0), tc), best(g.mean(1), tr)


IF9_HEADER = 24      # = model.HEADER


def with_letters(gel: np.ndarray) -> np.ndarray:
    """The gel area with a white strip on top naming the lanes (the sheet prints
    them only once, above the top row)."""
    strip = np.full((IF9_HEADER, gel.shape[1], 3), 255, np.uint8)
    for (a, b), t in zip(IF9_LANES_X, ("ELP", "G", "A", "M", "K", "L")):
        (tw, _), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.putText(strip, t, ((a + b - tw) // 2, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (70, 70, 70), 1, cv2.LINE_AA)
    return np.vstack([strip, gel])


def split_if9(img_bgr: np.ndarray):
    """Cut a 9 IF sheet. Returns cells in sample order 1..9; each image is the
    gel area of one sample at the reference size (350 x 180) with a 24 px strip
    of lane letters on top (the model skips the strip)."""
    H, W = img_bgr.shape[:2]
    fx, fy = W / IF9_SIZE[0], H / IF9_SIZE[1]
    ref = cv2.resize(img_bgr, IF9_SIZE, interpolation=cv2.INTER_AREA) if (W, H) != IF9_SIZE else img_bgr
    dx, dy = _if9_offset(ref)
    out = []
    for r, row in enumerate(IF9_POS):
        for c, pos in enumerate(row):
            x0, y0 = IF9_COL_X0[c] + dx, IF9_ROW_Y0[r] + dy
            box = (int(round(x0 * fx)), int(round(y0 * fy)),
                   int(round((x0 + IF9_W) * fx)), int(round((y0 + IF9_H) * fy)))
            box = (max(0, box[0]), max(0, box[1]), min(W, box[2]), min(H, box[3]))
            im = ref[max(0, y0):y0 + IF9_H, max(0, x0):x0 + IF9_W]
            if im.shape[:2] != (IF9_H, IF9_W):
                im = cv2.resize(img_bgr[box[1]:box[3], box[0]:box[2]], (IF9_W, IF9_H), interpolation=cv2.INTER_AREA)
            out.append({"position": pos, "row": r + 1, "col": c + 1, "box": box, "image": with_letters(im)})
    return sorted(out, key=lambda c: c["position"])
