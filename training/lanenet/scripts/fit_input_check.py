"""Fit the "is this an IFE sample?" check on folds 1-4 and measure it on fold 0.

The limit uses IFE samples only. Unrelated pictures (example photos and icons shipped
with installed Python packages, plus synthetic noise) are used only to measure it.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
import cv2, numpy as np
from ife import input_check as ic
from ife.data import PROCESSED, load_manifest, load_strip_manifest
from ife.strips import to_canonical

QUANTILE = 99.8      # share of the fitted IFE samples that must pass


def unrelated(seed=1, crops=10):
    import importlib.util
    r = np.random.default_rng(seed)
    for m in ("sklearn", "skimage", "matplotlib"):
        spec = importlib.util.find_spec(m)
        for f in sorted(p for e in ("jpg", "jpeg", "png", "tif") for p in Path(spec.origin).parent.rglob("*." + e)) if spec else []:
            im = cv2.imread(str(f))
            if im is None or min(im.shape[:2]) < 128:
                continue
            h, w = im.shape[:2]
            for k in range(crops):
                s = int(r.integers(100, min(h, w) + 1)); y, x = r.integers(0, h - s + 1), r.integers(0, w - s + 1)
                yield np.ascontiguousarray((im[y:y + s, x:x + s] if k else im)[..., ::-1])
    for _ in range(300):
        yield cv2.GaussianBlur(r.integers(0, 255, (128, 128, 3), np.uint8), (0, 0), r.uniform(.3, 12))
    for v in (0, 128, 255):
        yield np.full((128, 128, 3), v, np.uint8)


if __name__ == "__main__":
    T, F, K = [], [], []
    for k, (man, file, prep) in enumerate([(load_manifest(), "crops.npy", np.asarray), (load_strip_manifest(), "strips.npy", lambda x: to_canonical(np.asarray(x)))]):
        X = np.load(PROCESSED / file, mmap_mode="r"); ix = np.flatnonzero(man.fold >= 0)      # locked test never read
        T.append(np.stack([ic.thumbnail(prep(X[i])) for i in ix])); F.append(man.fold.to_numpy()[ix]); K.append(np.full(len(ix), k))
    T, F, K = map(np.concatenate, (T, F, K))
    ref = {"n": 2, "faintest": T[F != 0, -1].min()}
    for k in (0, 1):
        t = T[(F != 0) & (K == k)]; m, c = ic.fit(t)
        ref |= {f"mean{k}": m, f"comps{k}": c, f"limit{k}": np.percentile(ic.error(t, m, c), QUANTILE)}
    ic.PATH.parent.mkdir(exist_ok=True); np.savez(ic.PATH, **ref); chk = ic.InputCheck()
    for k, n in enumerate(("gel samples", "strips")):
        v = chk.score(T[(F == 0) & (K == k)]); print(f"{n}: wrongly flagged {(v > 1).sum()} of {len(v)} held-out samples")
    u = ~np.array([chk([to_canonical(im)])[0] for im in unrelated()]); n = len(u) - 303
    print(f"unrelated pictures: flagged {u[:n].sum()} of {n} photo and icon crops, {u[n:-3].sum()} of 300 noise images, {u[-3:].sum()} of 3 blank images")
