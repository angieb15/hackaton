"""New data (gels100). Step 1: describe. Step 2: split 80/20 by whole sheet, lock validation."""
import csv, os, shutil, subprocess, sys
from collections import Counter
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

SRC = sys.argv[1] if len(sys.argv) > 1 else "gels100"     # folder with the sheets + answers.csv
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASSES = ["Negative", "IgG-κ", "IgG-λ", "IgA-κ", "IgA-λ", "IgM-κ", "IgM-λ", "Free κ", "Free λ", "Two clones"]
rows = list(csv.DictReader(open(os.path.join(SRC, "answers.csv"), encoding="utf-8-sig")))
for r in rows:
    r["cls"] = r["answer"] if r["answer"] in CLASSES else "Two clones"
y = np.array([r["cls"] for r in rows]); g = np.array([r["gel"] for r in rows])

# pick the sheet split (20 sheets) whose class mix is closest to the whole - decided before any model exists
best = None
for seed in range(200):
    for k, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(y, y, g)):
        if len(set(g[te])) != 20:
            continue
        dev = sum(abs(np.mean(y[te] == c) - np.mean(y == c)) for c in CLASSES)
        if best is None or dev < best[0]:
            best = (dev, seed, k, te)
val_gels = sorted(set(g[best[3]]))

for d in ("data/train", "data/LOCKED_val"):
    os.makedirs(os.path.join(B, d), exist_ok=True)
fields = list(rows[0].keys())
with open(os.path.join(B, "data/train_answers.csv"), "w", newline="", encoding="utf-8") as ft, \
        open(os.path.join(B, "data/LOCKED_val/val_answers.csv"), "w", newline="", encoding="utf-8") as fv:
    wt, wv = csv.DictWriter(ft, fields), csv.DictWriter(fv, fields)
    wt.writeheader(); wv.writeheader()
    for r in rows:
        (wv if r["gel"] in val_gels else wt).writerow(r)
for img in sorted({r["image"] for r in rows}):
    dst = "data/LOCKED_val" if img[:-4] in val_gels else "data/train"
    shutil.copy2(os.path.join(SRC, img), os.path.join(B, dst, img))
subprocess.run(f"cd '{B}/data/LOCKED_val' && find . -type f | sort | xargs sha256sum > ../val_fingerprint.sha256 && chmod -R a-w .", shell=True, check=True)

tr = np.array([r["gel"] not in val_gels for r in rows])
ct, cv_ = Counter(y[tr]), Counter(y[~tr])
nt, nv = tr.sum(), (~tr).sum()
st, sv = nt - ct["Negative"], nv - cv_["Negative"]
print(f"sheets: train {len(set(g[tr]))}, val {len(val_gels)}   samples: train {nt} ({nt/len(y):.0%}), val {nv} ({nv/len(y):.0%})")
print("| type | train | % of train | % of train sick | val | % of val | % of val sick | total |")
for c in CLASSES:
    a, b = ct[c], cv_[c]
    print(f"| {c} | {a} | {a/nt:.1%} | {'' if c == 'Negative' else f'{a/st:.1%}'} | {b} | {b/nv:.1%} | "
          f"{'' if c == 'Negative' else f'{b/sv:.1%}'} | {a+b} |")
print(f"| sick total | {st} | {st/nt:.1%} | | {sv} | {sv/nv:.1%} | | {st+sv} |")
print("\nTwo-clone details:", Counter(r["answer"] for r in rows if r["cls"] == "Two clones").most_common())
print("validation sheets:", val_gels)
