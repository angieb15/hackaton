"""Find the nine samples of a sheet by the gels themselves: no printed mark, letter or fixed size is used.

What is always there is the stain: every sample has six lanes side by side, and its first lane (ELP) starts with
the albumin band, with clean gel above it. The search runs from coarse to fine:
  1. the tilt at which the lanes stand upright;
  2. across: lane spacing, sample spacing and position that put stain in the 18 lanes and none between them;
  3. down: the three heights at which the ELP lanes start;
  4. each sample is then moved onto its own albumin band.
All four quarter turns are tried; upside down or sideways the lanes and the albumin do not fit.
"""
from __future__ import annotations
import cv2
import numpy as np
from . import geometry as geo

SIDE = 480                                              # working size (long side)
LANE = float(np.diff(geo.LANE_X[[0, 5]])[0] / 5 * geo.CELL_W)       # lane spacing in the networks' layout
CENTRES = (geo.LANE_X - geo.LANE_X[0]) * geo.CELL_W / LANE          # lane centres, in lane spacings from ELP
ALBUMIN = 27.                                           # height of the albumin band in the networks' layout
MIN_SCORE, MIN_ALONE, SURE = .48, .57, .62              # sheets score .73+ when full, other pictures and wrong turns below .50


def stain(rgb):
    """0..1: how much purple dye there is; grey ink, shadows and paper give 0."""
    x = rgb.astype(np.float32)
    k = max(1, round(max(rgb.shape[:2]) / 90))
    small = cv2.resize(rgb, (max(8, rgb.shape[1] // k), max(8, rgb.shape[0] // k)), interpolation=cv2.INTER_AREA)
    paper = cv2.GaussianBlur(cv2.dilate(small, np.ones((13, 13), np.uint8)), (0, 0), 5)
    x /= np.maximum(cv2.resize(paper, rgb.shape[1::-1]).astype(np.float32), 25)
    s = np.minimum(x[..., 2], 1) - x[..., 1]
    return np.clip((s - .03) / .45, 0, 1)


def _box(mask, margin):
    ys, xs = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    h, w = mask.shape
    my, mx = margin * (ys[-1] - ys[0] + 1), margin * (xs[-1] - xs[0] + 1)
    return max(0, xs[0] - mx) / w, max(0, ys[0] - my) / h, min(w, xs[-1] + 1 + mx) / w, min(h, ys[-1] + 1 + my) / h


def close_ups(rgb):
    """For a photo that shows more than the sheet (a camera above a table): where to look for the gels.
    Yields (x0, y0, x1, y1), picture: first the sheet of paper, then the surroundings of the purple stain.
    The picture is that part of the photo with everything beside the paper painted white. Nothing is yielded
    when the sheet fills the photo. This only takes the table away; the cut itself is made by the gels."""
    H, W = rgb.shape[:2]
    k = SIDE / max(H, W)
    im = cv2.GaussianBlur(cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), (0, 0), 1)
    h, w = im.shape[:2]

    def part(box, paper=None):
        x0, y0, x1, y1 = int(box[0] * W), int(box[1] * H), round(box[2] * W), round(box[3] * H)
        out = rgb[y0:y1, x0:x1].copy()
        if paper is not None:
            m = cv2.resize(paper, (W, H), interpolation=cv2.INTER_NEAREST)[y0:y1, x0:x1] == 0
            out[m] = np.median(im[(paper > 0) & (light > cut)], axis=0)
        return (x0, y0, x1, y1), out

    # paper: the bright area, with the gels in it closed (they are framed by white gaps)
    light = im.min(2)
    cut, m = cv2.threshold(light, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(cv2.copyMakeBorder(m, 20, 20, 20, 20, cv2.BORDER_CONSTANT), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))[20:-20, 20:-20]
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    outlines, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if outlines:
        hull = cv2.convexHull(max(outlines, key=cv2.contourArea))
        area = cv2.contourArea(hull)
        if .08 * h * w < area < .9 * h * w and area > .85 * np.prod(cv2.minAreaRect(hull)[1]):       # a four-sided sheet
            paper = cv2.fillConvexPoly(np.zeros((h, w), np.uint8), hull, 1)
            yield part(_box(paper > 0, .01), cv2.erode(paper, np.ones((3, 3), np.uint8)))
    # a table as white as the paper: the purple itself
    s = (stain(im) > .15).astype(np.uint8)
    s = cv2.morphologyEx(cv2.morphologyEx(s, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(s)
    if n > 1:
        box = _box(lab == 1 + int(st[1:, 4].argmax()), .3)
        if (box[2] - box[0]) * (box[3] - box[1]) < .8:
            yield part(box)


def _rotate(im, deg):
    h, w = im.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2 - .5, h / 2 - .5), deg, 1)
    return cv2.warpAffine(im, M, (w, h)), np.vstack([M, [0, 0, 1]])


def _tilt(s):
    """The rotation (degrees) that makes the lanes vertical: lane edges are then sharpest."""
    sharp = lambda d: float((np.diff(np.sqrt(_rotate(s, d)[0]).mean(0)) ** 2).sum())
    d = max(np.arange(-12, 12.1, 1), key=sharp)
    return max(np.arange(d - 1, d + 1.01, .2), key=sharp)


def _top(q):
    """Mean of the most stained third of every column: empty places on the sheet then do not dilute it."""
    n = max(1, q.shape[0] // 3)
    return np.partition(q, -n, axis=0)[-n:].mean(0)


def _across(s):
    """-> (score, x of the first ELP lane, lane spacing, sample spacing)."""
    w = s.shape[1]
    p = _top(np.sqrt(s)); p = p / (np.percentile(p, 97) + 1e-6)
    c = np.r_[0, np.cumsum(np.minimum(p, 1))]
    at = lambda a, b: (np.interp(b, np.arange(w + 1), c) - np.interp(a, np.arange(w + 1), c)) / np.maximum(b - a, 1e-6)
    best = (-9, 0, 0, 0)
    for lane in np.arange(w / 45, w / 17.5, .2):
        for gap in np.arange(5.55, 8.6, .08):                       # from one ELP lane to the next, in lanes
            step = gap * lane; right = w - 2 * step - 5.3 * lane
            if right < .4 * lane:
                break
            x = np.arange(.4 * lane, right, max(1., .12 * lane))[:, None, None]
            m = x + np.arange(3)[None, :, None] * step + CENTRES[None, None] * lane
            on = at(m - .22 * lane, m + .22 * lane)
            off = np.concatenate([at(m[..., :1] - .56 * lane, m[..., :1] - .44 * lane), at(m[..., :-1] + .46 * lane, m[..., :-1] + .54 * lane),
                                  at(m[..., 5:] + .46 * lane, m[..., 5:] + .58 * lane)], -1)
            # stain in the lanes, most of all in ELP; clean gaps; nothing beside the three samples
            v = .5 * np.minimum(on, .8).mean((1, 2)) + .5 * on[..., 0].min(1) - off.mean((1, 2))
            v -= .5 * (at(np.maximum(m[:, 0, 0] - 3 * lane, 0), m[:, 0, 0] - .5 * lane) + at(m[:, 2, 5] + .5 * lane, np.minimum(m[:, 2, 5] + 3 * lane, w)))
            i = int(v.argmax())
            if v[i] > best[0]:
                best = (float(v[i]), float(x[i, 0, 0]), float(lane), float(step))
    return best


def _down(s, x, lane, step):
    """-> (score, height of the first albumin band, row spacing)."""
    h = s.shape[0]
    cols = [s[:, max(0, int(x + i * step - .25 * lane)):int(x + i * step + .25 * lane) + 1].mean(1) for i in range(3)]
    others = np.mean([s[:, int(x + i * step + CENTRES[k] * lane - .25 * lane):int(x + i * step + CENTRES[k] * lane + .25 * lane) + 1].mean(1)
                      for i in range(3) for k in range(1, 6)], axis=0)
    c = [np.r_[0, np.cumsum(v)] for v in cols]; o = np.r_[0, np.cumsum(others)]
    at = lambda q, a, b: (np.interp(b, np.arange(h + 1), q) - np.interp(a, np.arange(h + 1), q)) / np.maximum(b - a, 1e-6)
    best = (-9, 0, 0)
    for row in np.arange(2.6 * lane, min(6.5 * lane, h / 2.45), .5):
        y = np.arange(.12 * lane, h - 2.6 * row, .5)
        if not len(y):
            continue
        m = y[:, None] + np.arange(3)[None] * row
        v = 0
        for q in c:
            band = at(q, m - .10 * lane, m + .10 * lane)
            above = at(q, np.maximum(m - .65 * lane, 0), m - .30 * lane)
            body = at(q, m + .3 * lane, m + .7 * row)
            v = v + np.minimum(band, .7).mean(1) + .3 * np.minimum(body, .5).mean(1) - 1.5 * above.mean(1)
        v = v / 3 - .8 * at(o, m - .10 * lane, m + .15 * lane).mean(1) + .4 * at(o, m + .4 * row, m + .75 * row).mean(1)
        i = int(v.argmax())
        if v[i] > best[0]:
            best = (float(v[i]), float(y[i]), float(row))
    return best


def _own_place(s, x, y, lane, row):
    """Move one sample onto its own albumin band: (x, y), or None if the band is too faint to tell."""
    a, b, c, d = int(x - .55 * lane), int(x + .55 * lane) + 1, int(y - .45 * lane), int(y + .45 * lane) + 1
    if a < 0 or c < 0:
        return None
    p = s[c:d, a:b]
    if p.size == 0 or p.max() < .12:
        return None
    r = p.mean(1); t = np.flatnonzero(r > .5 * r.max())
    lane_x = s[c:int(y + .6 * row), a:b].mean(0); u = np.flatnonzero(lane_x > .5 * lane_x.max())
    return a + (u[0] + u[-1]) / 2, c + (t[0] + t[-1]) / 2


def _fit(rgb):
    k = SIDE / max(rgb.shape[:2])
    s0 = stain(cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA))
    s, R = _rotate(s0, _tilt(s0))
    sx, x, lane, step = _across(s)
    if lane == 0:
        return -9, None, 0
    sy, y, row = _down(s, x, lane, step)
    if row == 0:
        return -9, None, 0
    ij = [((n % 3), 2 - n // 3) for n in range(9)]                  # samples 1-3 are the bottom row
    guess = np.float32([[x + i * step, y + j * row] for i, j in ij])
    own = [_own_place(s, gx, gy, lane, row) for gx, gy in guess]
    seen = np.array([o is not None for o in own])
    place, count = guess.copy(), 0                                  # count: samples whose albumin is where it should be
    if seen.sum() >= 4:
        A, fits = cv2.estimateAffine2D(guess[seen], np.float32([o for o in own if o is not None]), method=cv2.RANSAC, ransacReprojThreshold=.12 * lane)
        if A is not None and np.abs(A[:, :2] - np.eye(2)).max() < .06:
            place = guess @ A[:, :2].T + A[:, 2]
            at = np.array(ij)[seen][fits.ravel() > 0]
            # first and last row and column all hold a sample: the numbering is certain
            count = len(at) if len(at) and (np.ptp(at, axis=0) == 2).all() else 0
    # one map per sample: samples may be closer together or further apart than on the training sheets
    fx = lane / LANE
    fy = float(np.clip(row / geo.STEP_Y, .85 * fx, 1.2 * fx))
    K = np.array([[k, 0, .5 * k - .5], [0, k, .5 * k - .5], [0, 0, 1]])
    back = np.linalg.inv(R @ K)
    Hs = []
    for n in range(9):
        ox, oy = geo.cell_origin(n + 1)
        ox, oy = ox + geo.LANE_X[0] * geo.CELL_W, oy + ALBUMIN
        px, py = place[n]
        Hs.append(back @ np.array([[fx, 0, px - fx * ox], [0, fy, py - fy * oy], [0, 0, 1.]]))
    return (sx + min(sy, 1)) / 2, np.stack(Hs), count


def find_gels(rgb, turns=(0, 2, 1, 3)):
    """RGB picture -> (quarter turns to upright, nine homographies layout -> turned picture, score, samples) or None.
    `samples` counts the albumin bands seen in place; 0 = a whole outer row or column may be empty, so that the
    cut can be one place off and its numbering must not be trusted."""
    fits = []
    for t in turns:
        fits.append((t, *_fit(np.ascontiguousarray(np.rot90(rgb, t)))))
        if t == 0 and fits[0][1] >= SURE:                           # nearly always upright: then the other turns are skipped
            break
    t, score, Hs, count = max(fits, key=lambda f: f[1])
    return (t, Hs, score, count) if score >= (MIN_SCORE if count else MIN_ALONE) else None
