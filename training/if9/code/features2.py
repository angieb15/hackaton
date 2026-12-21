"""Step 3 (new data): cut a 'SYNTHETIC 9 IF' sheet into 9 samples and turn each into numbers.
All positions were measured on the TRAIN sheets only."""
import cv2
import numpy as np
from scipy.ndimage import grey_opening, uniform_filter1d
from scipy.signal import find_peaks

COL_X0 = [72, 422, 772]                 # left edge of the 3 sample columns
ROW_Y0 = {0: 195, 1: 428, 2: 662}       # top of the gel area in each sheet row (0 = top)
W, H = 350, 180
POS = {7: (0, 0), 8: (0, 1), 9: (0, 2), 4: (1, 0), 5: (1, 1), 6: (1, 2), 1: (2, 0), 2: (2, 1), 3: (2, 2)}
# lanes inside one sample (x from the sample's left edge)
LANES = {"ELP": (13, 52), "G": (72, 106), "A": (128, 162), "M": (184, 218), "K": (239, 272), "L": (295, 329)}
NAMES = list(LANES)
TOPHAT = 41          # rows: wider than a sharp band, narrower than the smear
BINS = 30            # 180 rows -> 30 segments of 6 rows


def cut(sheet, position):
    r, c = POS[int(position)]
    y0, x0 = ROW_Y0[r], COL_X0[c]
    return sheet[y0:y0 + H, x0:x0 + W]


def stain(sample):
    """Violet stain: blue minus green (grey text and lines give ~0, white gives ~0)."""
    s = sample[..., 0].astype(np.float32) - sample[..., 1].astype(np.float32)
    return np.clip(s - np.percentile(s, 10), 0, None)


def profiles(sample):
    s = stain(sample)
    p = []
    for n in NAMES:
        x0, x1 = LANES[n]
        q = (x1 - x0) // 4
        p.append(uniform_filter1d(s[:, x0 + q:x1 - q].mean(1), 3))
    p = np.array(p)
    return p, p - grey_opening(p, size=(1, TOPHAT))


def _bins(p):
    e = np.linspace(0, p.shape[-1], BINS + 1).astype(int)
    return np.stack([p[..., a:b].mean(-1) for a, b in zip(e[:-1], e[1:])], -1)


def features(sample):
    p, th = profiles(sample)
    sp = p[0].max() + 1.0
    f = [_bins(p).ravel() / sp, _bins(th).ravel() / sp, _bins(p).ravel(), _bins(th).ravel()]
    heavy, light = th[1:4], th[4:6]
    same = np.array([np.max(np.minimum(heavy[i], light[j])) for i in range(3) for j in range(2)])
    f += [same, same / sp]
    f += [th.max(1), th.max(1) / sp, p.max(1), p.mean(1), th[1:].max(1) / (p[1:].max(1) + 1)]
    f += [np.array([th[4].max() - th[5].max(), (th[4].max() + 1) / (th[5].max() + 1),
                    th[1:4].max() / (th[4:6].max() + 1)])]
    f += [clone_features(th)]
    return np.concatenate([np.ravel(x) for x in f]).astype(np.float32)


STRONG = 30      # top-hat height of a clear sharp band (noise and smear stay below ~20)
NEAR = 7         # rows: two bands closer than this are "at the same height"


def clone_features(th):
    """How many separate sharp bands, and how they pair up - for 'Two clones'."""
    peaks = {}
    for i, n in enumerate(NAMES[1:], 1):
        idx, _ = find_peaks(th[i], prominence=8, distance=6)
        peaks[n] = [(int(j), float(th[i][j])) for j in idx if th[i][j] >= STRONG]
    out = []
    for n in NAMES[1:]:                                    # per lane: count, top-2 heights, gap between them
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


def names():
    out = []
    for kind in ("profile/SP", "narrow/SP", "profile", "narrow"):
        out += [f"{kind.split('/')[0]}_{n}_seg{k}" + ("_relSP" if "/SP" in kind else "") for n in NAMES for k in range(BINS)]
    pairs = [f"{h}+{l}" for h in "GAM" for l in "KL"]
    out += [f"sameheight_{x}" for x in pairs] + [f"sameheight_{x}_relSP" for x in pairs]
    for kind in ("narrow_max", "narrow_max_relSP", "profile_max", "profile_mean", "narrow_vs_total"):
        out += [f"{kind}_{n}" for n in (NAMES if kind != "narrow_vs_total" else NAMES[1:])]
    out += ["K_minus_L", "K_over_L", "heavy_over_light"]
    for n in NAMES[1:]:
        out += [f"bands_{n}", f"band1_{n}", f"band2_{n}", f"band_gap_{n}"]
    return out + ["pairs", "pair_heights", "pair_heavy_lanes", "pair_light_lanes", "pair1", "pair2",
                  "lone_light_n", "lone_light_max", "lone_heavy_n", "lone_heavy_max", "heavy_lanes_banded", "light_lanes_banded"]


# ---- chosen in step 6 (cross-validation on TRAIN): only the summary measurements, without the raw profile segments ----
_KEEP = None


def names_compact():
    return [n for n in names() if "_seg" not in n]


def features_compact(sample):
    global _KEEP
    if _KEEP is None:
        _KEEP = np.array(["_seg" not in n for n in names()])
    return features(sample)[_KEEP]
