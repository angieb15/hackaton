"""Classical floor: narrow-band peaks per lane + 'aligned heavy and light' rule.

Thresholds are fitted on development folds and scored out of fold.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np
from scipy.ndimage import gaussian_filter1d as gf
from ife import geometry as geo
from ife.data import PROCESSED, TEST_FOLD, load_manifest
from ife.labels import PATTERNS
from ife.metrics import summarise


def responses(crops):
    c = [int((v * geo.CELL_W + geo.MARGIN) * geo.X_SCALE) for v in geo.LANE_X]
    out = []
    for i in range(0, len(crops), 500):
        od = -np.log((crops[i:i + 500].min(-1).astype(np.float32) + 1) / 256)
        p = np.stack([np.median(od[:, :, k - 7:k + 7], 2) for k in c], 1)
        out.append(gf(p, 1.5, axis=-1) - gf(p, 7, axis=-1))
    return np.concatenate(out)[..., 80:235]


def predict(R, t, tol=3):
    peak = (R > t) & (R >= np.roll(R, 1, -1)) & (R > np.roll(R, -1, -1))
    near = np.stack([np.roll(R, s, -1) for s in range(-tol, tol + 1)]).max(0) > t
    heavy, light = peak[:, 1:4], near[:, 4:6]
    y = np.zeros((len(R), 8), bool)
    for h in range(3):
        for l in range(2):
            y[:, 2 * h + l] = (heavy[:, h] & light[:, l]).any(-1)
    free = peak[:, 4:6] & near[:, :1] & ~near[:, 1:4].any(1, keepdims=True)
    y[:, 6:] = free.any(-1)
    return y


if __name__ == "__main__":
    d = load_manifest(); m = (d.fold != TEST_FOLD).to_numpy()
    R = responses(np.load(PROCESSED / "crops.npy", mmap_mode="r")[m])
    y, f = d.loc[m, PATTERNS].to_numpy(bool), d.fold[m].to_numpy()
    grid = np.arange(.03, .16, .01); P = {t: predict(R, t) for t in grid}
    oof = np.zeros_like(y)
    for k in range(5):
        t = max(grid, key=lambda t: (P[t] == y).all(1)[f != k].mean()); oof[f == k] = P[t][f == k]
    print({k: round(float(v), 4) for k, v in summarise(oof, y).items()})
