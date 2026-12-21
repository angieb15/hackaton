"""Step 3: check the cutting on train sheets, show one sample's profiles, measure all TRAIN samples."""
import csv, os, sys
import cv2, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from features2 import COL_X0, ROW_Y0, POS, W, H, LANES, NAMES, cut, profiles, features_compact as features, names_compact as names

B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, OUT = os.path.join(B, "data"), os.path.join(B, "out"); os.makedirs(OUT, exist_ok=True)
rows = list(csv.DictReader(open(os.path.join(DATA, "train_answers.csv"), encoding="utf-8")))
CLASSES = ["Negative", "IgG-κ", "IgG-λ", "IgA-κ", "IgA-λ", "IgM-κ", "IgM-λ", "Free κ", "Free λ"]
cls = lambda r: r["answer"] if r["answer"] in CLASSES else "Two clones"
COL = {"ELP": "#777777", "G": "#3b6fd8", "A": "#2a9d8f", "M": "#e9a23b", "K": "#c4458a", "L": "#7b3fbf"}
LBL = {"K": "κ", "L": "λ"}

# 1. the cutting, drawn on one train sheet
sheet = cv2.imread(os.path.join(DATA, "train", rows[0]["image"]))
vis = sheet.copy()
for pos, (r, c) in POS.items():
    x0, y0 = COL_X0[c], ROW_Y0[r]
    cv2.rectangle(vis, (x0, y0), (x0 + W, y0 + H), (0, 0, 220), 2)
    cv2.putText(vis, str(pos), (x0 + 6, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 220), 2)
    for n, (a, b) in LANES.items():
        cv2.rectangle(vis, (x0 + a, y0 + 2), (x0 + b, y0 + H - 2), (0, 160, 0), 1)
cv2.imwrite(os.path.join(OUT, "step3_cutting.png"), vis)

# 2. profiles of 3 example samples
ex = [next(r for r in rows if cls(r) == c) for c in ("Negative", "IgG-κ", "Two clones")]
fig, ax = plt.subplots(3, 3, figsize=(15, 10), gridspec_kw={"width_ratios": [1, 1.4, 1.4]})
plt.rcParams["font.family"] = "DejaVu Sans"
for i, r in enumerate(ex):
    s = cut(cv2.imread(os.path.join(DATA, "train", r["image"])), r["sample"])
    p, th = profiles(s)
    ax[i, 0].imshow(s[..., ::-1]); ax[i, 0].set_title(f"{r['answer']}  ({r['image']} #{r['sample']})", fontsize=10)
    for n, (a, b) in LANES.items():
        ax[i, 0].add_patch(plt.Rectangle((a, 1), b - a, H - 3, fill=False, ec=COL[n], lw=1.3))
        ax[i, 0].text((a + b) / 2, H + 12, LBL.get(n, n), ha="center", color=COL[n], weight="bold")
    ax[i, 0].set_xticks([]); ax[i, 0].set_yticks([])
    for k, (d, t) in enumerate(((p, "1. lane profile (all stain)"), (th, "2. after top-hat: sharp bands only"))):
        for j, n in enumerate(NAMES):
            ax[i, k + 1].plot(d[j], color=COL[n], lw=2, label=LBL.get(n, n))
        ax[i, k + 1].set_title(t, fontsize=10); ax[i, k + 1].legend(fontsize=7, ncol=6)
        ax[i, k + 1].set_xlabel("row inside the sample (top -> bottom)")
fig.suptitle("Step 3 (new data) - how a sample becomes numbers", fontsize=13)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "step3_features.png"), dpi=105)

# 3. measure every TRAIN sample
sheets = {}
X, y, gel = [], [], []
for r in rows:
    if r["image"] not in sheets:
        sheets[r["image"]] = cv2.imread(os.path.join(DATA, "train", r["image"]))
    X.append(features(cut(sheets[r["image"]], r["sample"]))); y.append(cls(r)); gel.append(r["gel"])
X = np.stack(X)
np.savez_compressed(os.path.join(OUT, "train_features.npz"), X=X, y=np.array(y), gel=np.array(gel),
                    answer=np.array([r["answer"] for r in rows]))
print(f"train samples measured: {X.shape[0]}   numbers per sample: {X.shape[1]}   names ok: {len(names()) == X.shape[1]}"
      f"   NaN/inf: {bool(~np.isfinite(X).all())}")
nm = names(); y = np.array(y)
for f, cs in (("sameheight_G+K", ("Negative", "IgG-κ", "IgG-λ", "Free κ")), ("sameheight_M+L", ("Negative", "IgM-λ", "IgM-κ", "Free λ"))):
    v = X[:, nm.index(f)]
    print(f"  {f}: " + ", ".join(f"{c} {np.median(v[y == c]):.1f}" for c in cs))
