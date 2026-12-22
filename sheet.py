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
# "9 IF" sheet PHOTO: 3 x 3 samples (lanes ELP G A M K L), numbered from the BOTTOM
# row up: 7 8 9 / 4 5 6 / 1 2 3. The photo may be shifted, rotated (~2 deg), lit
# unevenly; the sheet is found by aligning the photo to a reference sheet (ECC),
# then each sample is cut between its corner marks (420 x 225 px).
# --------------------------------------------------------------------------- #
IF9_SIZE = (1800, 1350)                  # (width, height) of the reference photo
IF9_W, IF9_H = 420, 225                  # one sample (gel area between the corner marks)
IF9_HEADER = 24                          # = model.HEADER
IF9_LANES_X = [(18, 63), (86, 131), (154, 198), (223, 265), (289, 334), (357, 402)]
_IF9 = None


def _if9_ref():
    """Reference sheet: corner marks of the 9 samples + alignment templates (made from the training photos)."""
    global _IF9
    if _IF9 is None:
        import os, sys
        res = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
        z = np.load(os.path.join(res, "models", "if9_align.npz"))
        canon = z["canon"].astype(np.float32)
        t = {0.25: z["t25"].astype(np.float32), 0.5: z["t50"].astype(np.float32)}
        m = {ds: _if9_mask(canon, t[ds].shape, ds) for ds in t}
        _IF9 = (canon.reshape(9, 4, 2), t, m)
    return _IF9


def looks_like_if9(img_bgr: np.ndarray) -> bool:
    """A landscape 4:3 photo, like the 9 IF sheet photos."""
    h, w = img_bgr.shape[:2]
    return abs((w / h) / (IF9_SIZE[0] / IF9_SIZE[1]) - 1) < 0.06


def _if9_prep(img, ds):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.resize(g, None, fx=ds, fy=ds, interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g, (0, 0), 1.5)
    hp = g - cv2.GaussianBlur(g, (0, 0), 32 * ds)       # remove lighting / vignette, keep print and bands
    return (hp / (hp.std() + 1e-6)).astype(np.float32)


def _if9_mask(canon, shape, ds):
    """Only the printed sheet is matched, not the photo's dark frame (which does not move with the sheet)."""
    x0, y0 = canon.min(0) - (60, 150)
    x1, y1 = canon.max(0) + (60, 60)
    m = np.zeros(shape, np.uint8)
    m[int(y0 * ds):int(y1 * ds), int(x0 * ds):int(x1 * ds)] = 1
    return m


IF9_MIN_SCORE = 0.45      # real sheet photos score 0.65-0.9; a photo without the sheet (or cut wrongly) < 0.2
IF9_PRINT_MIN = 0.55      # printed parts only: sheets with 0-9 samples 0.77-0.98; not a sheet <= 0.27
_IF9_PRINT = {}


def _if9_print_mask(ds):
    """The printed sheet without the 9 gel areas (letters, corner marks, numbers, bars): what every
    sheet has, however many samples were run on it."""
    if ds not in _IF9_PRINT:
        canon, _, MK = _if9_ref()
        m = MK[ds].copy()
        for q in canon:
            c = q.mean(0)
            cv2.fillPoly(m, [(((q - c) * 0.97 + c) * ds).astype(np.int32)], 0)
        _IF9_PRINT[ds] = m
    return _IF9_PRINT[ds]


def _if9_print_search(g, T):
    """For a sheet with few samples (the gel areas match nothing): find it by its printing,
    anywhere in the photo and at 70-135% size. Returns (score, warp reference->photo) or None."""
    _, _, MK = _if9_ref()
    MP = _if9_print_mask(0.25)
    ys, xs = np.nonzero(MK[0.25])
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    tpl, msk = T[y0:y1, x0:x1], MP[y0:y1, x0:x1].astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    pad = g.shape[1] // 5
    gp = cv2.copyMakeBorder(g, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    cands = []
    for sc in np.arange(0.70, 1.36, 0.05):
        t = cv2.resize(tpl, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        m = cv2.resize(msk, None, fx=sc, fy=sc, interpolation=cv2.INTER_NEAREST)
        r = cv2.matchTemplate(gp, t, cv2.TM_CCORR_NORMED, mask=m)
        r[~np.isfinite(r)] = 0
        _, v, _, (u, w) = cv2.minMaxLoc(r)
        cands.append((v, sc, u - pad, w - pad))
    best = None
    for v, sc, u, w in [(0, 1.0, x0, y0)] + sorted(cands, reverse=True)[:3]:
        W0 = np.array([[sc, 0, u - sc * x0], [0, sc, w - sc * y0]], np.float32)
        try:
            cc, Wf = cv2.findTransformECC(T, g, W0, cv2.MOTION_AFFINE, crit, MP, 5)
        except cv2.error:
            continue
        if best is None or cc > best[0]:
            best = (cc, Wf)
    return best


def _if9_wide_search(g, T, MK):
    """Coarse search for the sheet anywhere in the photo, at 70-135% of the usual size:
    template matching of the printed-sheet part of the reference, then ECC from there.
    Returns (score, warp reference->photo) or None."""
    ys, xs = np.nonzero(MK)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    tpl = T[y0:y1, x0:x1]
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    pad = g.shape[1] // 5                      # the sheet may reach the edge of the photo
    gp = cv2.copyMakeBorder(g, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    cands = []
    for sc in np.arange(0.70, 1.36, 0.05):
        t = cv2.resize(tpl, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        r = cv2.matchTemplate(gp, t, cv2.TM_CCOEFF_NORMED)
        _, v, _, (u, w) = cv2.minMaxLoc(r)
        cands.append((v, sc, u - pad, w - pad))
    best = None
    for v, sc, u, w in sorted(cands, reverse=True)[:3]:
        W0 = np.array([[sc, 0, u - sc * x0], [0, sc, w - sc * y0]], np.float32)
        try:
            cc, Wf = cv2.findTransformECC(T, g, W0, cv2.MOTION_AFFINE, crit, MK, 5)
        except cv2.error:
            continue
        if best is None or cc > best[0]:
            best = (cc, Wf)
    return best


def quick_find_if9(photo: np.ndarray):
    """Fast check for the live camera view (~0.1 s): is a 9 IF sheet in the picture, and where?
    Returns (score 0..1, outline: 4 corners of the sheet's printed area on the photo)."""
    _, T, MK = _if9_ref()
    H, W = photo.shape[:2]
    ref = cv2.resize(photo, IF9_SIZE, interpolation=cv2.INTER_AREA) if (W, H) != IF9_SIZE else photo
    g = _if9_prep(ref, 0.25)
    T, MK = T[0.25], MK[0.25]
    ys, xs = np.nonzero(MK)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    tpl = T[y0:y1, x0:x1]
    pad = g.shape[1] // 5
    gp = cv2.copyMakeBorder(g, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    msk = _if9_print_mask(0.25)[y0:y1, x0:x1].astype(np.float32)
    best = (-1.0, 1.0, 0, 0)
    for sc in np.arange(0.70, 1.36, 0.05):
        t = cv2.resize(tpl, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        m = cv2.resize(msk, None, fx=sc, fy=sc, interpolation=cv2.INTER_NEAREST)
        r = cv2.matchTemplate(gp, t, cv2.TM_CCORR_NORMED, mask=m)
        r[~np.isfinite(r)] = 0
        _, v, _, (u, w) = cv2.minMaxLoc(r)
        if v > best[0]:
            best = (v, sc, u - pad, w - pad)
    v, sc, u, w = best
    canon = _if9_ref()[0].reshape(-1, 2)
    (a, b), (c, d) = canon.min(0), canon.max(0)              # printed area of the reference sheet
    box = np.array([[a, b], [c, b], [c, d], [a, d]], np.float32)
    box = (box * 0.25 - (x0, y0)) * sc + (u, w)              # -> photo at 1/4 size
    box = box / 0.25 * (W / IF9_SIZE[0], H / IF9_SIZE[1])
    return float(v), box.round(1).tolist()


def find_if9(photo: np.ndarray):
    """2x3 matrix: reference sheet -> photo (at reference size), and the match score (0..1)."""
    _, T, MK = _if9_ref()
    crit = lambda n: (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, n, 1e-6)
    g = _if9_prep(photo, 0.25)
    best = None
    for dx in (0, -6, 6):
        for dy in (0, -6, 6):
            W0 = np.eye(2, 3, dtype=np.float32); W0[0, 2], W0[1, 2] = dx, dy
            try:
                cc, Wf = cv2.findTransformECC(T[0.25], g, W0, cv2.MOTION_AFFINE, crit(200), MK[0.25], 5)
            except cv2.error:
                continue
            if best is None or cc > best[0]:
                best = (cc, Wf)
            if cc > 0.6:
                break
        if best and best[0] > 0.6:
            break
    if best is None or best[0] < 0.6:
        # The sheet is not where the training photos had it (a hand-held or webcam photo):
        # look for it over the whole photo and at other sizes, then refine as above.
        wide = _if9_wide_search(g, T[0.25], MK[0.25])
        if wide is not None and (best is None or wide[0] > best[0]):
            best = wide
    mask = MK
    if best is None or best[0] < 0.6:
        # Few samples on the sheet (empty places match nothing): find it by its printing alone.
        pr = _if9_print_search(g, T[0.25])
        if pr is not None and pr[0] >= IF9_PRINT_MIN:
            best, mask = pr, {0.5: _if9_print_mask(0.5)}
    if best is None or best[0] < IF9_MIN_SCORE:
        raise ValueError("9 IF sheet not found in the photo - place the whole sheet inside the frame and try again")
    Wm = best[1].copy(); Wm[:, 2] *= 2
    try:
        cc, Wm = cv2.findTransformECC(T[0.5], _if9_prep(photo, 0.5), Wm, cv2.MOTION_AFFINE, crit(100), mask[0.5], 5)
    except cv2.error:
        cc = best[0]
    M = Wm.copy(); M[:, 2] *= 2
    return M, float(cc)


def with_letters(gel: np.ndarray) -> np.ndarray:
    """The gel area with a white strip on top naming the lanes (the sheet prints
    them only above the top row and below the bottom row)."""
    strip = np.full((IF9_HEADER, gel.shape[1], 3), 255, np.uint8)
    for (a, b), t in zip(IF9_LANES_X, ("ELP", "G", "A", "M", "K", "L")):
        (tw, _), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.putText(strip, t, ((a + b - tw) // 2, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (70, 70, 70), 1, cv2.LINE_AA)
    return np.vstack([strip, gel])


def split_if9(img_bgr: np.ndarray):
    """Cut a 9 IF sheet photo. Returns cells in sample order 1..9: box on the original
    photo, quad (4 corners on the original photo), image = gel area 420 x 225 with a
    24 px strip of lane letters on top (the model skips the strip), and the match score."""
    H, W = img_bgr.shape[:2]
    fx, fy = W / IF9_SIZE[0], H / IF9_SIZE[1]
    ref = cv2.resize(img_bgr, IF9_SIZE, interpolation=cv2.INTER_AREA) if (W, H) != IF9_SIZE else img_bgr
    M, score = find_if9(ref)
    canon = _if9_ref()[0]
    dst = np.float32([[0, 0], [IF9_W, 0], [IF9_W, IF9_H], [0, IF9_H]])
    rc = {1: (3, 1), 2: (3, 2), 3: (3, 3), 4: (2, 1), 5: (2, 2), 6: (2, 3), 7: (1, 1), 8: (1, 2), 9: (1, 3)}
    out = []
    for pos in range(1, 10):
        q = cv2.transform(canon[pos - 1][None], M)[0]                     # corners on the reference-size photo
        gel = cv2.warpPerspective(ref, cv2.getPerspectiveTransform(q, dst), (IF9_W, IF9_H), flags=cv2.INTER_AREA)
        qo = q * (fx, fy)
        box = (int(max(0, qo[:, 0].min())), int(max(0, qo[:, 1].min())), int(min(W, qo[:, 0].max())), int(min(H, qo[:, 1].max())))
        out.append({"position": pos, "row": rc[pos][0], "col": rc[pos][1], "box": box,
                    "quad": qo.round(1).tolist(), "image": with_letters(gel), "score": score})
    return out
