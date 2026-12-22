"""
Read a photo from the terminal, with the same networks as the station: a 9 IF sheet in any
orientation, or a picture of one sample.

    python analyze.py sheet.jpg --out results/
writes  <name>_marked.png  (the picture turned upright, with the bands the answer rests on)
        <name>.json        (per sample: answer, confidence, why unsure, score of each antibody)

    python analyze.py sample.jpg --rules      the earlier analysis by written rules, one sample
writes  <name>_annotated.png  (lanes + bands, red = narrow/monoclonal-like)
        <name>_profiles.png   (densitometry curve of every lane)
        <name>.json           (all measurements + interpretation)
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np


def plot_profiles(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from gel_analyzer import LANE_NAME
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


def by_rules(img, stem):
    from gel_analyzer import analyze, draw
    res = analyze(img)
    cv2.imwrite(stem + "_annotated.png", draw(img, res))
    plot_profiles(res, stem + "_profiles.png")
    with open(stem + ".json", "w") as f:
        json.dump(res.to_dict(), f, indent=2, default=float)
    print(f"RESULT: {res.call}   (confidence {res.confidence:.0%}, category={res.category})")
    for r in res.reasons:
        print("  -", r)
    print(f"files: {stem}_annotated.png, {stem}_profiles.png, {stem}.json")


def by_networks(img, stem, layout):
    import sheet
    from model import GelModel
    from store import LABEL_TEXT, ab_text
    layout, up, cells = sheet.cut(img, layout)
    readings = GelModel.load().read([c["crop"] for c in cells], cells[0]["kind"], cells[0]["reliable"])
    out = []
    for c, r in zip(cells, readings):
        seen = " + ".join(ab_text(h, l) for h, l in r.antibodies) or "Negative"
        text = f"{LABEL_TEXT['review']} (closest: {seen})" if r.label == "review" and r.why_unsure != "not an IFE sample" \
            else LABEL_TEXT["review"] if r.label == "review" else seen
        print(f"  sample {c['position']}: {text:45s} confidence {r.confidence:.0%}{'  <- ' + r.why_unsure if r.why_unsure else ''}")
        out.append(dict(sample=c["position"], answer=None if r.label == "review" else seen, closest=seen, confidence=r.confidence,
                        why_unsure=r.why_unsure, scores=r.scores, networks_agree=f"{r.votes}/{r.networks}"))
        sheet.draw_marks(up, c, r.band)
    cv2.imwrite(stem + "_marked.png", up)
    with open(stem + ".json", "w") as f:
        json.dump(dict(layout=layout, samples=out), f, indent=2, ensure_ascii=False)
    print(f"files: {stem}_marked.png, {stem}.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--out", default="results")
    ap.add_argument("--layout", default="auto", help="auto, if9, 1x1, 3x3 ... (default: auto)")
    ap.add_argument("--rules", action="store_true", help="use the written rules instead of the networks (one sample)")
    a = ap.parse_args()

    img = cv2.imread(a.image)
    if img is None:
        raise SystemExit(f"cannot read {a.image}")
    os.makedirs(a.out, exist_ok=True)
    stem = os.path.join(a.out, os.path.splitext(os.path.basename(a.image))[0])
    by_rules(img, stem) if a.rules else by_networks(img, stem, a.layout)


if __name__ == "__main__":
    main()
