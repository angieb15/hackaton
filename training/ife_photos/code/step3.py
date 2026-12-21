"""Step 3: find the sheet in every photo (the app's way, not the CSV corners), cut 9 samples, measure."""
import csv, os, sys, collections, time
import numpy as np, cv2
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import align as AL, features3 as F

SRC = sys.argv[1]
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(B, "out")
CL = ["Negative", "IgG-κ", "IgG-λ", "IgA-κ", "IgA-λ", "IgM-κ", "IgM-λ", "Free κ", "Free λ"]
z = np.load(os.path.join(OUT, "align_template.npz"))
T = {0.25: z["t25"], 0.5: z["t50"]}
CANON = z["canon"].reshape(9, 4, 2)
MASK = {ds: AL.sheet_mask(z["canon"], T[ds].shape, ds) for ds in T}


def one(item):
    img, rows = item
    photo = cv2.imread(os.path.join(SRC, img))
    M, cc = AL.find(photo, T, MASK)
    out = []
    for r in rows:
        k = int(r["sample"])
        s = F.cut(photo, M, CANON[k - 1])
        true_q = np.float32([list(map(float, x.split())) for x in r["sample_quad"].split(";")])
        err = float(np.abs(cv2.transform(CANON[k - 1][None], M)[0] - true_q).max())
        t = cv2.resize(cv2.cvtColor(s, cv2.COLOR_BGR2GRAY), (42, 22), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        t -= t.mean(); t /= np.linalg.norm(t) + 1e-6
        out.append((F.features(s), r, err, cc, t))
    return out


if __name__ == "__main__":
    rows = list(csv.DictReader(open(os.path.join(SRC, "answers.csv"), encoding="utf-8-sig")))
    by = collections.defaultdict(list)
    for r in rows:
        by[r["image"]].append(r)
    t0 = time.time()
    with ProcessPoolExecutor(4) as ex:
        res = [x for part in ex.map(one, sorted(by.items()), chunksize=8) for x in part]
    X = np.stack([x[0] for x in res])
    R = [x[1] for x in res]
    err = np.array([x[2] for x in res])
    np.save(os.path.join(OUT, "thumbs.npy"), np.stack([x[4] for x in res]))
    y = np.array([r["answer"] if r["answer"] in CL else "More than one clone" for r in R])
    np.savez_compressed(os.path.join(OUT, "train_features.npz"), X=X, y=y, gel=np.array([r["image"] for r in R]),
                        answer=np.array([r["answer"] for r in R]), quality=np.array([r["quality"] for r in R]),
                        exposure=np.array([float(r["exposure"]) for r in R]), cut_err=err)
    print(f"{len(y)} samples, {X.shape[1]} numbers each, {time.time() - t0:.0f}s; NaN/inf: {not np.isfinite(X).all()}")
    print(f"cut vs CSV corners: median {np.median(err):.2f}px, 99% {np.percentile(err, 99):.2f}px, max {err.max():.2f}px")
    print("names ok:", len(F.names()) == X.shape[1])
