"""Step 5: near-identical samples check, then 5 folds x 3 repeats; a whole sheet (photo) always in one part."""
import json, os
from collections import Counter
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(B, "out")
d = np.load(os.path.join(OUT, "train_features.npz"))
X, y, gel, q = d["X"], d["y"], d["gel"], d["quality"]
ORDER = ["Negative", "IgG-κ", "IgG-λ", "IgA-κ", "IgA-λ", "IgM-κ", "IgM-λ", "Free κ", "Free λ", "More than one clone"]

# near-identical samples across photos: grey thumbnails of the cut samples (made in step 3)
T = np.load(os.path.join(OUT, "thumbs.npy"))
sick = np.where(y != "Negative")[0]
S = T[sick] @ T[sick].T
S[gel[sick][:, None] == gel[sick][None, :]] = 0
best = S.max(1)
print(f"sick samples: most similar sick sample on ANOTHER photo - median corr {np.median(best):.3f}, max {best.max():.3f}, "
      f"pairs > 0.98: {int((np.triu(S) > 0.98).sum())}")

group = np.array([sorted(set(gel)).index(g) for g in gel])
strat = np.array([f"{a}|{b}" for a, b in zip(y, q)])        # keep classes AND photo quality balanced
folds = []
for rep in range(3):
    for k, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(y, strat, group)):
        folds.append({"repeat": rep + 1, "fold": k + 1, "train": tr.tolist(), "test": te.tolist()})
print("\nRepeat 1 - test part of each fold:")
print("| fold | photos | samples | " + " | ".join(ORDER) + " | good/medium/poor |")
for f in folds[:5]:
    te = np.array(f["test"]); c = Counter(y[te]); cq = Counter(q[te])
    print(f"| {f['fold']} | {len(set(gel[te]))} | {len(te)} | " + " | ".join(str(c[k]) for k in ORDER) +
          f" | {cq['good']}/{cq['medium']}/{cq['poor']} |")
leak = sum(len(set(group[f['train']]) & set(group[f['test']])) for f in folds)
cover = all(sorted(sum((f["test"] for f in folds[r * 5:(r + 1) * 5]), [])) == list(range(len(y))) for r in range(3))
print(f"\nphotos split between learn/test: {leak}   every sample tested once per repeat: {cover}")
json.dump({"group": group.tolist(), "folds": folds}, open(os.path.join(OUT, "step5_folds.json"), "w"))
