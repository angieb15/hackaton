"""Group near-duplicates, split (locked test + 5 folds), cache the 128 px images.

python training/lanenet/scripts/prepare_strips.py IMAGE_DIR CSV
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
import cv2, numpy as np, pandas as pd
from scipy.sparse.csgraph import connected_components
from ife.paths import DATA
from ife.strips import manifest_from_csv

src, csv = Path(sys.argv[1]), Path(sys.argv[2]); OUT = DATA / "processed"
d = manifest_from_csv(csv)
with ThreadPoolExecutor(6) as ex:
    X = np.stack(list(ex.map(lambda p: cv2.cvtColor(cv2.imread(str(src / p)), cv2.COLOR_BGR2RGB), d.PATH)))
g = np.stack([cv2.resize(cv2.GaussianBlur(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), (3, 3), 0)[22:], (48, 40), interpolation=cv2.INTER_AREA).ravel() for x in X]).astype(np.float32)
g -= g.mean(1, keepdims=True); g /= np.linalg.norm(g, axis=1, keepdims=True)
d["group"] = connected_components(g @ g.T > .98, directed=False)[1]          # near-duplicates share a group
fold = np.zeros(len(d), int); rng = np.random.default_rng(0); weight = np.array([.2] + [.16] * 5)
for c, q in d.groupby("label"):                                              # groups never span classes (checked below)
    sizes = q.groupby("group").size().sample(frac=1, random_state=0).sort_values(ascending=False, kind="stable")
    load = np.zeros(6)
    for k, n in sizes.items():                                               # big groups first, to the emptiest part
        b = int(np.argmin((load + n) / weight)); load[b] += n; fold[q.index[q.group == k]] = b - 1
d["fold"] = fold
assert (d.groupby("group").label.nunique() == 1).all() and (d.groupby("group").fold.nunique() == 1).all()
np.save(OUT / "strips.npy", X); d.to_csv(OUT / "strips.csv", index=False)
print(pd.crosstab(d.answer, d.fold, margins=True).to_string()); print("groups", d.group.nunique())
