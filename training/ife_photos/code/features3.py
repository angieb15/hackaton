"""Step 3 (photos, IFE_train): cut each sample from a photo and turn it into numbers.
Sample = 420 x 225 px (gel area between the corner marks), lanes ELP G A M K L.
All band strengths are relative to the ELP lane of the same sample (exposure varies 0.5-2.0)."""
import numpy as np, cv2
from scipy.ndimage import grey_opening, uniform_filter1d
from scipy.signal import find_peaks

W, H = 420, 225
LANES = {"ELP": (18, 63), "G": (86, 131), "A": (154, 198), "M": (223, 265), "K": (289, 334), "L": (357, 402)}
NAMES = list(LANES)
TOPHAT = 17          # rows: wider than a sharp band, narrower than a smear (chosen on train: step 3)
NEAR = 9             # rows: bands closer than this are "at the same height"
STRONG = 0.25        # sharp band: top-hat >= 25% of the ELP lane's strongest band (chosen on train: step 3)
PROM = 0.04
TOPHAT_WIDE = 35     # second, wider filter: keeps THICK bands (dense bands, doublets) that the narrow one shaves off


def cut(photo, M, quad_ref):
    """quad_ref: 4 corners in the reference sheet; M: reference -> photo (2x3)."""
    q = cv2.transform(np.float32(quad_ref)[None], M)[0]
    T = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
    return cv2.warpPerspective(photo, T, (W, H), flags=cv2.INTER_AREA)


def stain(s):
    """Violet stain = blue minus green, minus the local paper level (grey or green tint -> 0)."""
    s = s.astype(np.float32)
    v = s[..., 0] - s[..., 1]
    v = cv2.medianBlur(v, 3)
    return np.clip(v - np.percentile(v, 15), 0, None)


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


def features(s):
    p, th = profiles(s)
    thw, edge = wide(s)
    sw = np.array([np.max(np.minimum(thw[1 + i], thw[4 + j])) for i in range(3) for j in range(2)])
    hv, lt = th[1:4], th[4:6]
    same = np.array([np.max(np.minimum(hv[i], lt[j])) for i in range(3) for j in range(2)])
    f = [same, th.max(1), p.max(1), p.mean(1), th[1:].max(1) / (p[1:].max(1) + 1e-3),
         np.array([th[4].max() - th[5].max(), th[1:4].max() - th[4:6].max(), p[4].mean() - p[5].mean()]),
         clone_features(th), thw.max(1), edge.max(1), sw]
    return np.concatenate([np.ravel(x) for x in f]).astype(np.float32)


def names():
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
