"""
Synthetic IFE gel generator - labelled data for development and testing,
until enough real (anonymised) lab gels are collected.

Each gel has 6 lanes: SP, G, A, M, K, L.
Labels: "negative", "G-K", "G-L", "A-K", "A-L", "M-K", "M-L", "free-K", "free-L".

Usage:
    python synthetic_gels.py --n 300 --out data/synthetic
writes PNG images + labels.csv (filename,label).
"""
from __future__ import annotations

import argparse
import csv
import os

import cv2
import numpy as np

LABELS = ["negative", "G-K", "G-L", "A-K", "A-L", "M-K", "M-L", "free-K", "free-L"]


def _g(y, mu, sigma, amp):
    return amp * np.exp(-0.5 * ((y - mu) / sigma) ** 2)


def lane_profiles(label: str, h: int, rng: np.random.Generator) -> dict:
    y = np.arange(h) / h
    gamma_mu = rng.uniform(0.15, 0.25)          # where polyclonal Ig sits
    poly = {  # (amplitude, extra shift, width)
        "G": (rng.uniform(90, 170), 0.00, rng.uniform(0.06, 0.10)),
        "A": (rng.uniform(10, 50), 0.07, rng.uniform(0.05, 0.08)),
        "M": (rng.uniform(0, 25), 0.03, rng.uniform(0.05, 0.08)),
        "K": (rng.uniform(80, 150), 0.00, rng.uniform(0.07, 0.10)),
        "L": (rng.uniform(40, 100), 0.03, rng.uniform(0.07, 0.10)),
    }
    if label != "negative" and rng.random() < 0.4:      # immunoparesis
        for k in poly:
            a, s, w = poly[k]
            poly[k] = (a * rng.uniform(0.2, 0.6), s, w)

    prof = {k: _g(y, gamma_mu + s, w, a) for k, (a, s, w) in poly.items()}

    # serum protein lane: gamma + beta + alpha2 + alpha1 + albumin
    sp = _g(y, gamma_mu, 0.08, rng.uniform(60, 110))
    for mu, sig, amp in [(0.50, 0.05, (60, 110)), (0.62, 0.04, (50, 100)),
                         (0.72, 0.012, (30, 70)), (0.88, 0.025, (170, 230))]:
        sp += _g(y, mu + rng.uniform(-0.02, 0.02), sig * rng.uniform(0.8, 1.2), rng.uniform(*amp))
    prof["SP"] = sp

    if label != "negative":
        pos = rng.uniform(0.12, 0.6)
        sig = rng.uniform(0.006, 0.018)
        amp = rng.uniform(25, 160)                       # includes faint (hard) bands
        if label.startswith("free-"):
            heavy, light = None, label[-1]
        else:
            heavy, light = label.split("-")
        if heavy:
            prof[heavy] += _g(y, pos, sig, amp * rng.uniform(0.8, 1.2))
        prof[light] += _g(y, pos, sig, amp * rng.uniform(0.7, 1.2))
        prof["SP"] += _g(y, pos, sig, amp * rng.uniform(0.6, 1.0))
    return prof


# "lab" style = a different lab set-up (other stain, camera, contrast) - used to
# test that the app's model-update loop adapts to a new lab's images.
STYLES = {
    "default": dict(W=700, H=420, color=(0.25, 0.85, 1.0), contrast=1.0, noise=(1, 4)),
    "lab": dict(W=820, H=520, color=(0.55, 0.75, 0.6), contrast=0.6, noise=(3, 7)),
}


def render(label: str, rng: np.random.Generator, W=700, H=420, style="default") -> np.ndarray:
    st = STYLES[style]
    W, H = st["W"], st["H"]
    gx0, gy0 = int(rng.uniform(30, 50)), int(rng.uniform(70, 90))
    gx1, gy1 = W - int(rng.uniform(30, 50)), H - int(rng.uniform(25, 40))
    gh, gw = gy1 - gy0, gx1 - gx0
    stain = np.zeros((H, W), np.float32)
    stain[gy0:gy1, gx0:gx1] = rng.uniform(25, 40)        # gel background tint

    profs = lane_profiles(label, gh, rng)
    slot = gw / 6
    lane_w = slot * rng.uniform(0.55, 0.7)
    for i, name in enumerate(["SP", "G", "A", "M", "K", "L"]):
        c = gx0 + (i + 0.5) * slot + rng.uniform(-0.05, 0.05) * slot
        a, b = int(c - lane_w / 2), int(c + lane_w / 2)
        xs = np.arange(a, b)
        edge = np.clip(np.minimum(xs - a, b - xs) / 4.0, 0, 1)   # soft lane edges
        stain[gy0:gy1, a:b] += profs[name][:, None] * edge[None, :]

    # illumination gradient + noise + blur (camera / light box)
    yy, xx = np.mgrid[0:H, 0:W]
    stain += rng.uniform(-8, 8) * (xx / W) + rng.uniform(-8, 8) * (yy / H)
    stain *= st["contrast"]
    stain += rng.normal(0, rng.uniform(*st["noise"]), stain.shape)
    stain = cv2.GaussianBlur(stain, (0, 0), rng.uniform(0.8, 1.8))
    stain = np.clip(stain, 0, 240)

    cb, cg, cr = st["color"]
    img = np.stack([255 - cb * stain, 255 - cg * stain, 255 - cr * stain], -1)  # BGR dye colour
    img = np.clip(img, 0, 255).astype(np.uint8)
    for i, t in enumerate(["SP", "G", "A", "M", "K", "L"]):   # lane labels above gel
        cv2.putText(img, t, (int(gx0 + (i + 0.35) * slot), gy0 - 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2, cv2.LINE_AA)

    ang = rng.uniform(-1.5, 1.5)                                  # slightly rotated photo
    M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1.0)
    img = cv2.warpAffine(img, M, (W, H), borderValue=(255, 255, 255))
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(60, 95))])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def make_dataset(n: int, out: str, seed: int = 0, neg_frac: float = 0.3, style: str = "default"):
    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)
    rows = []
    for i in range(n):
        label = "negative" if rng.random() < neg_frac else rng.choice(LABELS[1:])
        fn = f"gel_{i:04d}.png"
        cv2.imwrite(os.path.join(out, fn), render(label, rng, style=style))
        rows.append((fn, label))
    with open(os.path.join(out, "labels.csv"), "w", newline="") as f:
        csv.writer(f).writerows([("filename", "label"), *rows])
    return rows


# --------------------------------------------------------------------------- #
# test-set sheets: rows x cols samples photographed together on one page
# --------------------------------------------------------------------------- #
def render_sheet(labels, rng, rows=3, cols=3, style="default"):
    cells = [render(l, rng, style=style) for l in labels]
    ch, cw = cells[0].shape[:2]
    gap_x, gap_y = int(cw * rng.uniform(0.04, 0.10)), int(ch * rng.uniform(0.04, 0.10))
    m = int(min(ch, cw) * 0.15)
    H, W = rows * ch + (rows - 1) * gap_y + 2 * m, cols * cw + (cols - 1) * gap_x + 2 * m
    page = np.full((H, W, 3), 255, np.uint8)
    for i, cell in enumerate(cells):
        r, c = divmod(i, cols)
        y, x = m + r * (ch + gap_y), m + c * (cw + gap_x)
        jy, jx = int(rng.integers(-gap_y // 3, gap_y // 3 + 1)), int(rng.integers(-gap_x // 3, gap_x // 3 + 1))
        y, x = max(0, y + jy), max(0, x + jx)
        page[y:y + ch, x:x + cw] = np.minimum(page[y:y + ch, x:x + cw], cell)
    page = cv2.resize(page, (W // 2, H // 2), interpolation=cv2.INTER_AREA)   # one photo of the whole sheet
    M = cv2.getRotationMatrix2D((W / 4, H / 4), rng.uniform(-0.8, 0.8), 1.0)
    return cv2.warpAffine(page, M, (W // 2, H // 2), borderValue=(255, 255, 255))


def make_sheets(n: int, out: str, seed: int = 0, rows=3, cols=3, style="default"):
    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)
    recs = []
    for s in range(n):
        labels = ["negative" if rng.random() < 0.3 else str(rng.choice(LABELS[1:])) for _ in range(rows * cols)]
        fn = f"sheet_{s:03d}.png"
        cv2.imwrite(os.path.join(out, fn), render_sheet(labels, rng, rows, cols, style))
        recs += [(fn, i + 1, l) for i, l in enumerate(labels)]
    with open(os.path.join(out, "labels.csv"), "w", newline="") as f:
        csv.writer(f).writerows([("sheet", "position", "label"), *recs])
    return recs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--style", default="default", choices=list(STYLES))
    ap.add_argument("--sheets", action="store_true", help="make 3x3 test-set sheets instead of single gels")
    a = ap.parse_args()
    if a.sheets:
        recs = make_sheets(a.n, a.out, a.seed, style=a.style)
        print(f"wrote {a.n} sheets ({len(recs)} samples) to {a.out}")
    else:
        rows = make_dataset(a.n, a.out, a.seed, style=a.style)
        print(f"wrote {len(rows)} gels to {a.out}")
