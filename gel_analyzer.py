"""
Second Look - immunofixation (IFE) gel analyzer.

Pipeline
--------
1. load image  -> "stain" map (how much dye is at each pixel)
2. find the gel area and split it into 6 lanes: SP, G, A, M, K, L(lambda)
3. per lane: vertical densitometry profile + baseline removal
4. find bands (peaks) and measure their WIDTH (FWHM) and sharpness
   - narrow & sharp  -> monoclonal candidate
   - wide & diffuse  -> polyclonal (normal)
5. match narrow bands between a heavy-chain lane (G/A/M) and a light-chain
   lane (K/L) at the same migration position -> interpretation
   ("IgG kappa", "No monoclonal band", "Needs further review", ...)

All thresholds live in Config so they can be tuned on real lab gels.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, grey_opening, minimum_filter1d, uniform_filter1d
from scipy.signal import find_peaks, peak_widths

LANES = ["SP", "G", "A", "M", "K", "L"]
HEAVY = ["G", "A", "M"]
LIGHT = ["K", "L"]
LANE_NAME = {"SP": "SP", "G": "IgG", "A": "IgA", "M": "IgM", "K": "kappa", "L": "lambda"}


@dataclass
class Config:
    n_lanes: int = 6
    lane_core_fraction: float = 0.55   # use only the centre of each lane (avoid edges)
    gel_threshold: float = 18.0        # stain level that separates gel from white page
    smooth_sigma: float = 1.5          # profile smoothing (fraction of px)
    baseline_window: float = 0.35      # baseline window, fraction of gel height
    min_prominence: float = 6.0        # minimal band height above baseline (stain units)
    min_rel_prominence: float = 0.12   # ...and relative to the strongest lane signal
    # narrow-band detector: morphological top-hat removes everything wider than
    # tophat_frac * gel height, so a sharp monoclonal band riding on top of the
    # broad polyclonal smear is still found.
    tophat_frac: float = 0.06
    narrow_min_prominence: float = 8.0   # top-hat height for a narrow candidate
    orphan_min_prominence: float = 18.0  # an UNPAIRED band must be stronger to count
    # top-hat height / total height above baseline. The "cap" that the top-hat
    # leaves on a pure broad polyclonal peak is small (<~0.1); a real monoclonal
    # spike sticks out of the smear much more.
    min_tophat_ratio: float = 0.15
    # a band is "narrow" (monoclonal-like) if FWHM < this fraction of gel height
    narrow_width_frac: float = 0.075
    # heavy/light bands are "at the same position" if closer than this fraction
    match_tol_frac: float = 0.06


@dataclass
class Band:
    lane: str
    position: float      # 0 = top of gel (application point) .. 1 = bottom
    pixel_y: int
    height: float        # prominence above local baseline
    width_px: float      # full width at half maximum
    width_frac: float    # width relative to gel height
    sharpness: float
    narrow: bool         # monoclonal-like?


@dataclass
class LaneResult:
    name: str
    x0: int
    x1: int
    profile: list
    baseline: list
    bands: list = field(default_factory=list)


@dataclass
class Result:
    call: str                     # short text for the screen
    category: str                 # "negative" | "monoclonal" | "review"
    heavy: Optional[str]
    light: Optional[str]
    confidence: float
    reasons: list
    lanes: dict
    gel_box: tuple                # (x0, y0, x1, y1)

    def to_dict(self):
        d = asdict(self)
        for ln in d["lanes"].values():   # profiles are long; keep json small
            ln.pop("profile", None)
            ln.pop("baseline", None)
        return d


# --------------------------------------------------------------------------- #
# image -> stain map
# --------------------------------------------------------------------------- #
def stain_map(img_bgr: np.ndarray) -> np.ndarray:
    """Dye amount per pixel. Coomassie / amido-black absorb red light, so
    255 - R works well for blue stains. Falls back to grayscale darkness."""
    if img_bgr.ndim == 2:
        return 255.0 - img_bgr.astype(np.float32)
    b, g, r = [img_bgr[:, :, i].astype(np.float32) for i in range(3)]
    blue_stain = 255.0 - r
    dark = 255.0 - (0.299 * r + 0.587 * g + 0.114 * b)
    return np.maximum(blue_stain, dark)


def _longest_run(mask: np.ndarray) -> tuple[int, int]:
    best, cur_start, best_rng = 0, None, (0, len(mask))
    for i, v in enumerate(list(mask) + [False]):
        if v and cur_start is None:
            cur_start = i
        elif not v and cur_start is not None:
            if i - cur_start > best:
                best, best_rng = i - cur_start, (cur_start, i)
            cur_start = None
    return best_rng


def find_gel_box(stain: np.ndarray, cfg: Config) -> tuple[int, int, int, int]:
    """Bounding box of the gel: the largest continuous block of stained rows/cols
    (this skips printed lane labels above the gel)."""
    # threshold adapts to pale gels (light stain / low contrast photos):
    # half of the typical gel level, but never above the configured value
    rows = uniform_filter1d(np.median(stain, axis=1), 5)
    thr = max(4.0, min(cfg.gel_threshold, 0.5 * float(np.percentile(rows, 90))))
    y0, y1 = _longest_run(rows > thr)
    cols = uniform_filter1d(np.median(stain[y0:y1], axis=0), 5)
    thr_c = max(4.0, min(cfg.gel_threshold, 0.5 * float(np.percentile(cols, 90))))
    x0, x1 = _longest_run(cols > thr_c)
    pad_y, pad_x = int(0.02 * (y1 - y0)), int(0.01 * (x1 - x0))
    return x0 + pad_x, y0 + pad_y, x1 - pad_x, y1 - pad_y


def split_lanes(stain: np.ndarray, box, cfg: Config) -> list[tuple[int, int]]:
    """Equal slots, then re-centre each slot on its own stain mass."""
    x0, y0, x1, y1 = box
    slot = (x1 - x0) / cfg.n_lanes
    core = slot * cfg.lane_core_fraction
    cols = np.mean(stain[y0:y1, x0:x1], axis=0)
    lanes = []
    for i in range(cfg.n_lanes):
        a, b = int(i * slot), int((i + 1) * slot)
        seg = cols[a:b] - np.percentile(cols[a:b], 10)
        seg = np.clip(seg, 0, None)
        if seg.sum() > 1e-6 and seg.max() > 8:
            c = a + float(np.sum(np.arange(len(seg)) * seg) / seg.sum())
            c = np.clip(c, a + core / 2, b - core / 2)   # don't drift out of slot
        else:
            c = (a + b) / 2
        lanes.append((int(x0 + c - core / 2), int(x0 + c + core / 2)))
    return lanes


# --------------------------------------------------------------------------- #
# lane -> bands
# --------------------------------------------------------------------------- #
def lane_profile(stain, x_rng, y_rng, cfg: Config):
    strip = stain[y_rng[0]:y_rng[1], x_rng[0]:x_rng[1]]
    prof = np.median(strip, axis=1)                    # median: robust to specks
    prof = gaussian_filter1d(prof, cfg.smooth_sigma)
    win = max(5, int(cfg.baseline_window * len(prof)))
    base = minimum_filter1d(prof, win, mode="nearest")
    base = uniform_filter1d(base, win, mode="nearest")
    base = np.minimum(base, prof)
    return prof, base


def _bands_from(signal, name, y_off, gel_h, min_prom, narrow):
    peaks, props = find_peaks(signal, prominence=min_prom, distance=max(3, int(0.03 * gel_h)))
    if len(peaks) == 0:
        return []
    widths, *_ = peak_widths(signal, peaks, rel_height=0.5)
    out = []
    for p, prom, w in zip(peaks, props["prominences"], widths):
        w = max(float(w), 1.0)
        out.append(Band(lane=name, position=round(p / gel_h, 4), pixel_y=int(p + y_off),
                        height=round(float(prom), 2), width_px=round(w, 2),
                        width_frac=round(w / gel_h, 4), sharpness=round(float(prom) / w, 3),
                        narrow=narrow))
    return out


def detect_bands(name, prof, base, y_off, gel_h, global_max, cfg: Config):
    """Two detectors:
    - broad bands on the baseline-corrected profile (for display / documentation)
    - narrow bands on the top-hat profile (monoclonal candidates)"""
    sig = prof - base
    min_prom = max(cfg.min_prominence, cfg.min_rel_prominence * global_max)
    broad = _bands_from(sig, name, y_off, gel_h, min_prom, narrow=False)

    th = prof - grey_opening(prof, size=max(5, int(cfg.tophat_frac * gel_h)))
    narrow = [b for b in _bands_from(th, name, y_off, gel_h, cfg.narrow_min_prominence, True)
              if b.width_frac < cfg.narrow_width_frac
              and b.height >= cfg.min_tophat_ratio * max(sig[b.pixel_y - y_off], 1.0)]
    # skip broad bands that coincide with a narrow one (same band, already reported)
    broad = [b for b in broad
             if all(abs(b.position - n.position) > cfg.match_tol_frac / 2 or b.width_frac >= 2 * n.width_frac
                    for n in narrow)]
    return sorted(broad + narrow, key=lambda b: b.position)


# --------------------------------------------------------------------------- #
# interpretation
# --------------------------------------------------------------------------- #
def interpret(lanes: dict[str, LaneResult], cfg: Config):
    narrow = {n: [b for b in lanes[n].bands if b.narrow] for n in LANES}
    reasons, pairs = [], []

    for h in HEAVY:
        for hb in narrow[h]:
            for l in LIGHT:
                for lb in narrow[l]:
                    d = abs(hb.position - lb.position)
                    if d <= cfg.match_tol_frac:
                        score = min(hb.height, lb.height) * (1 - d / cfg.match_tol_frac)
                        pairs.append((score, h, l, hb, lb))
    pairs.sort(key=lambda t: -t[0])

    used = set()
    clones = []
    for score, h, l, hb, lb in pairs:
        if id(hb) in used or id(lb) in used:
            continue
        used.update({id(hb), id(lb)})
        clones.append((score, h, l, hb, lb))
        reasons.append(f"Narrow band in {LANE_NAME[h]} (pos {hb.position:.2f}, width "
                       f"{hb.width_px:.0f}px) matches {LANE_NAME[l]} (pos {lb.position:.2f}).")

    orphan = [b for n in HEAVY + LIGHT for b in narrow[n]
              if id(b) not in used and b.height >= cfg.orphan_min_prominence]
    for b in orphan:
        reasons.append(f"Unpaired narrow band in {LANE_NAME[b.lane]} at pos {b.position:.2f} "
                       f"(width {b.width_px:.0f}px).")

    if len(clones) == 1 and not orphan:
        _, h, l, hb, lb = clones[0]
        conf = float(np.clip(0.5 + min(hb.height, lb.height) / 80, 0.55, 0.97))
        return dict(call=f"{LANE_NAME[h]} {LANE_NAME[l]}", category="monoclonal",
                     heavy=h, light=l, confidence=round(conf, 2), reasons=reasons)
    if len(clones) >= 2:
        names = " + ".join(f"{LANE_NAME[c[1]]} {LANE_NAME[c[2]]}" for c in clones)
        return dict(call=f"Possible biclonal: {names} - needs review", category="review",
                    heavy=clones[0][1], light=clones[0][2], confidence=0.5, reasons=reasons)
    if clones and orphan:
        _, h, l, *_ = clones[0]
        return dict(call=f"{LANE_NAME[h]} {LANE_NAME[l]} + extra band - needs review",
                    category="review", heavy=h, light=l, confidence=0.5, reasons=reasons)
    if orphan:
        lights = {b.lane for b in orphan if b.lane in LIGHT}
        heavies = {b.lane for b in orphan if b.lane in HEAVY}
        if lights and not heavies:
            l = sorted(lights)[0]
            reasons.append("Light-chain band without heavy chain: free light chain "
                           "(Bence-Jones) or IgD/IgE - send for IgD/IgE testing.")
            return dict(call=f"Free {LANE_NAME[l]} light chain? - needs review",
                        category="review", heavy=None, light=l, confidence=0.55, reasons=reasons)
        return dict(call="Unpaired band - needs review", category="review",
                    heavy=sorted(heavies)[0] if heavies else None, light=None,
                    confidence=0.45, reasons=reasons)
    reasons.append("Only diffuse (polyclonal) staining found in G/A/M/K/L lanes.")
    return dict(call="No monoclonal band detected", category="negative",
                heavy=None, light=None, confidence=0.8, reasons=reasons)


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #
def analyze(img_bgr: np.ndarray, cfg: Optional[Config] = None,
            gel_box=None, lane_bounds=None) -> Result:
    """gel_box=(x0,y0,x1,y1) and lane_bounds=[(x0,x1)*6] can be given when the
    station has a fixed jig (then detection is skipped and becomes repeatable)."""
    cfg = cfg or Config()
    stain = stain_map(img_bgr)
    box = tuple(gel_box) if gel_box else find_gel_box(stain, cfg)
    x0, y0, x1, y1 = box
    gel_h = y1 - y0
    bounds = lane_bounds or split_lanes(stain, box, cfg)

    profs = {}
    for name, xr in zip(LANES, bounds):
        profs[name] = (xr, *lane_profile(stain, xr, (y0, y1), cfg))
    global_max = max(float(np.max(p - b)) for _, p, b in profs.values() if True)

    lanes = {}
    for name, (xr, p, b) in profs.items():
        lr = LaneResult(name, int(xr[0]), int(xr[1]), p.round(2).tolist(), b.round(2).tolist())
        lr.bands = detect_bands(name, p, b, y0, gel_h, global_max, cfg)
        lanes[name] = lr

    interp = interpret(lanes, cfg)
    return Result(lanes=lanes, gel_box=tuple(int(v) for v in box), **interp)


def analyze_file(path: str, cfg: Optional[Config] = None, **kw) -> Result:
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    return analyze(img, cfg, **kw)


def draw(img_bgr: np.ndarray, res: Result, caption: bool = True) -> np.ndarray:
    """Annotated copy of the image: lanes, bands (red = narrow, gray = diffuse)."""
    out = img_bgr.copy()
    x0, y0, x1, y1 = res.gel_box
    cv2.rectangle(out, (x0, y0), (x1, y1), (0, 160, 0), 1)
    for ln in res.lanes.values():
        cv2.rectangle(out, (ln.x0, y0), (ln.x1, y1), (200, 200, 200), 1)
        for b in ln.bands:
            col = (0, 0, 230) if b.narrow else (140, 140, 140)
            half = int(b.width_px / 2)
            cv2.rectangle(out, (ln.x0, b.pixel_y - half), (ln.x1, b.pixel_y + half), col, 2)
    if not caption:
        return out
    h, w = out.shape[:2]
    bar = np.full((34, w, 3), 255, np.uint8)
    col = {"negative": (0, 140, 0), "monoclonal": (0, 0, 200), "review": (0, 120, 230)}[res.category]
    cv2.putText(bar, f"{res.call}  ({res.confidence:.0%})", (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2, cv2.LINE_AA)
    return np.vstack([out, bar])
