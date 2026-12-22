"""Corner error of the locator on gels it was not trained on (validation fold 0), full pipeline."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
import cv2, numpy as np
from ife import geometry as geo
from ife.paths import DATA
from ife.data import PROCESSED, load_manifest
from ife.locator import Locator
d = load_manifest(); g = d[d.fold == 0].drop_duplicates("image"); Hs = np.load(PROCESSED / "homographies.npz"); L = Locator()
r = np.random.default_rng(0); pts = np.concatenate([geo.cell_quad(s) for s in range(1, 10)])[None]
for name in ("as delivered", "re-photographed (rotation/zoom/shift)"):
    e, q = [], []
    for im, p in zip(g.image, g.path):
        I = cv2.cvtColor(cv2.imread(str(DATA / "raw" / p)), cv2.COLOR_BGR2RGB); T = np.eye(3)
        if name[0] == "r":
            T = np.vstack([cv2.getRotationMatrix2D((900, 675), r.uniform(-10, 10), r.uniform(.75, 1.05)), [0, 0, 1]]); T[:2, 2] += r.uniform(-60, 60, 2)
            I = cv2.warpPerspective(I, T, (1800, 1350))
        H, k = L(I); q.append((k["marks"], k["residual_px"]))
        e.append(np.inf if H is None else np.linalg.norm(cv2.perspectiveTransform(pts, H) - cv2.perspectiveTransform(pts, T @ Hs[im].reshape(3, 3)), axis=-1).max())
    print(f"{name}: worst-corner error px median {np.median(e):.1f} p95 {np.percentile(e, 95):.1f} max {max(e):.1f}; min marks {min(a for a, _ in q)}, max residual {max(b for _, b in q):.1f}px")
