"""
Analyse one gel photo.

    python analyze.py samples/example_ife.jpg --out results/
writes  <name>_annotated.png  (lanes + bands, red = narrow/monoclonal-like)
        <name>_profiles.png   (densitometry curve of every lane)
        <name>.json           (all measurements + interpretation, for the database)
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gel_analyzer import LANE_NAME, analyze, draw


def plot_profiles(res, path):
    fig, axes = plt.subplots(1, 6, figsize=(14, 4), sharey=True)
    for ax, (name, ln) in zip(axes, res.lanes.items()):
        p, b = np.array(ln.profile), np.array(ln.baseline)
        y = np.linspace(0, 1, len(p))
        ax.plot(p - b, y, color="#3a4fb0")
        for band in ln.bands:
            ax.axhline(band.position, color="#d62728" if band.narrow else "#999999",
                       lw=1.5 if band.narrow else 1, ls="-" if band.narrow else "--")
        ax.set_title(LANE_NAME[name])
        ax.set_xlabel("stain")
    axes[0].invert_yaxis()
    axes[0].set_ylabel("migration position (0 = top)")
    fig.suptitle(f"{res.call}  ({res.confidence:.0%})")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    img = cv2.imread(a.image)
    if img is None:
        raise SystemExit(f"cannot read {a.image}")
    res = analyze(img)

    os.makedirs(a.out, exist_ok=True)
    stem = os.path.join(a.out, os.path.splitext(os.path.basename(a.image))[0])
    cv2.imwrite(stem + "_annotated.png", draw(img, res))
    plot_profiles(res, stem + "_profiles.png")
    with open(stem + ".json", "w") as f:
        json.dump(res.to_dict(), f, indent=2, default=float)

    print(f"RESULT: {res.call}   (confidence {res.confidence:.0%}, category={res.category})")
    for r in res.reasons:
        print("  -", r)
    print(f"files: {stem}_annotated.png, {stem}_profiles.png, {stem}.json")


if __name__ == "__main__":
    main()
