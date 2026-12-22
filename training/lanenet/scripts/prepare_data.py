"""Pool the delivered folders, re-split BY GEL, and cache rectified crops.

Outputs data/processed/{manifest.csv, crops.npy}. `fold` is 0-4 for the
development set (cross-validation) and -1 for the locked test set.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import pandas as pd
from ife import geometry as geo
from ife.labels import PATTERNS, encode, parse_answer
from ife.paths import DATA

RAW, OUT = DATA / "raw", DATA / "processed"
N_TEST, N_FOLDS = 100, 5


def load() -> pd.DataFrame:
    parts = []
    for s in ("train", "test"):
        d = pd.read_csv(RAW / f"{s}_answers.csv", encoding="utf-8-sig")
        d["path"] = s + "/" + d["image"]
        parts.append(d)
    d = pd.concat(parts, ignore_index=True).sort_values(["image", "sample"], ignore_index=True)
    assert not d.duplicated(["image", "sample"]).any()
    assert (d.groupby("image")["sample"].nunique() == 9).all()
    return d


def split(d: pd.DataFrame, trials=20000, seed=0) -> dict[str, int]:
    """Grouped, multi-label stratified split: best of many random partitions."""
    Y = np.stack([encode(a) for a in d.answer])
    dens = d.band_density.map(lambda v: min(map(float, str(v).split(";"))) if v == v else np.nan)
    F = np.column_stack([Y, d.n_clones == 0, d.n_clones == 2, d.n_clones >= 3, dens < 1.0,
                         d.quality == "poor", d.quality == "good"]).astype(float)
    images, inv = np.unique(d.image, return_inverse=True)
    G = np.zeros((len(images), F.shape[1]))
    np.add.at(G, inv, F)
    sizes = [N_TEST] + [(len(images) - N_TEST) // N_FOLDS] * N_FOLDS
    part = np.repeat(np.arange(N_FOLDS + 1), sizes)
    expected = np.outer(np.array(sizes) / len(images), G.sum(0))
    rng, best = np.random.default_rng(seed), (np.inf, None)
    for _ in range(trials):
        p = rng.permutation(part)
        got = np.stack([np.bincount(p, G[:, j], N_FOLDS + 1) for j in range(G.shape[1])], 1)
        cost = ((got - expected) ** 2 / expected).max(0).sum()
        if cost < best[0]:
            best = (cost, p)
    return dict(zip(images, best[1] - 1))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load()
    d["fold"] = d.image.map(split(d))
    for i, p in enumerate(PATTERNS):
        d[p] = [int(encode(a)[i]) for a in d.answer]
    d["patterns"] = [";".join(parse_answer(a)) for a in d.answer]
    crops = np.lib.format.open_memmap(OUT / "crops.npy", "w+", np.uint8, (len(d), geo.CROP_H, geo.CROP_W, 3))

    def work(item):
        _, g = item
        photo = cv2.cvtColor(cv2.imread(str(RAW / g.path.iloc[0])), cv2.COLOR_BGR2RGB)
        H = geo.grid_homography({s: geo.parse_quad(q) for s, q in zip(g["sample"], g.sample_quad)})
        for i, s in zip(g.index, g["sample"]):
            crops[i] = geo.rectify(photo, H, s)
        return g.image.iloc[0], H.ravel()

    with ThreadPoolExecutor(6) as ex:
        Hs = dict(ex.map(work, d.groupby("image")))
    crops.flush()
    np.savez(OUT / "homographies.npz", **Hs)
    d.to_csv(OUT / "manifest.csv", index=False)
    print(d.groupby("fold")[PATTERNS].sum().assign(neg=d[d.n_clones == 0].groupby("fold").size(),
          tri=d[d.n_clones >= 3].groupby("fold").size(), n=d.groupby("fold").size()).to_string())


if __name__ == "__main__":
    main()
