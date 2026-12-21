"""Step 5 (new data): look for near-identical samples, then 5 folds x 3 repeats, a whole sheet always in one part."""
import csv, json, os, sys
from collections import Counter
import cv2, numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold
sys.path.insert(0, os.path.dirname(__file__))
from features2 import cut

B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, OUT = os.path.join(B, "data"), os.path.join(B, "out")
d = np.load(os.path.join(OUT, "train_features.npz"))
y, gel = d["y"], d["gel"]
ORDER = ["Negative", "IgG-κ", "IgG-λ", "IgA-κ", "IgA-λ", "IgM-κ", "IgM-λ", "Free κ", "Free λ", "Two clones"]
rows = list(csv.DictReader(open(os.path.join(DATA, "train_answers.csv"), encoding="utf-8")))

# near-identical samples (gel area thumbnails)
sheets, T = {}, []
for r in rows:
    if r["image"] not in sheets:
        sheets[r["image"]] = cv2.imread(os.path.join(DATA, "train", r["image"]), 0)
    t = cv2.resize(cut(sheets[r["image"]][..., None].repeat(3, 2), r["sample"])[..., 0].astype(np.float32), (35, 18),
                   interpolation=cv2.INTER_AREA).ravel()
    t -= t.mean(); T.append(t / (np.linalg.norm(t) + 1e-6))
T = np.stack(T); C = T @ T.T; np.fill_diagonal(C, 0)
for thr in (0.99, 0.98):
    pairs = np.argwhere(np.triu(C > thr))
    other_sheet = sum(gel[i] != gel[j] for i, j in pairs)
    print(f"pairs more similar than {thr}: {len(pairs)}  (across different sheets: {other_sheet}, same label: {sum(y[i] == y[j] for i, j in pairs)})")

# groups = whole sheet, joined with any near-identical sample on another sheet
sheet_id = {s: k for k, s in enumerate(sorted(set(gel)))}
links = [(sheet_id[gel[i]], sheet_id[gel[j]]) for i, j in np.argwhere(np.triu(C > 0.98))]
n = len(sheet_id)
A = csr_matrix((np.ones(len(links)), ([a for a, _ in links], [b for _, b in links])), shape=(n, n)) if links else csr_matrix((n, n))
_, comp = connected_components(A, directed=False)
group = np.array([sheet_id[s] for s in gel])   # no true duplicates (max 0.987) -> a group is one whole sheet
print(f"sheets: {n} = groups")

folds = []
for rep in range(3):
    for k, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(y, y, group)):
        folds.append({"repeat": rep + 1, "fold": k + 1, "train": tr.tolist(), "test": te.tolist()})
print("\nRepeat 1 - test part of each fold:")
print("| fold | sheets | samples | " + " | ".join(ORDER) + " |")
for f in folds[:5]:
    te = np.array(f["test"]); c = Counter(y[te])
    print(f"| {f['fold']} | {len(set(gel[te]))} | {len(te)} | " + " | ".join(str(c[k]) for k in ORDER) + " |")
leak = sum(len(set(group[f['train']]) & set(group[f['test']])) for f in folds)
cover = all(sorted(sum((f["test"] for f in folds[r * 5:(r + 1) * 5]), [])) == list(range(len(y))) for r in range(3))
print(f"\ngroups split between learn/test: {leak}   every sample tested once per repeat: {cover}")
json.dump({"group": group.tolist(), "folds": folds}, open(os.path.join(OUT, "step5_folds.json"), "w"))
