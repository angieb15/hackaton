"""Check every truth label against the pixels (no model involved).

For each labelled clone, measure the narrow-band response at `band_top` in the
lanes that must show it; for negatives, look for any narrow band.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
import numpy as np
from ife.data import PROCESSED, band_rows, load_manifest
from ife.labels import PATTERNS, chain_flags, encode
from rule_baseline import responses

d = load_manifest(); R = responses(np.load(PROCESSED / "crops.npy", mmap_mode="r")); B = band_rows(d) - 80
bad_flags = sum(chain_flags(encode(r.answer)) != {k: getattr(r, k) for k in "GAMKL"} or encode(r.answer).sum() != r.n_clones for r in d.itertuples())
n, weak = 0, []
for i, k in np.argwhere(~np.isnan(B)):
    a = int(round(B[i, k])); lanes = [4 + k % 2] + ([1 + k // 2] if k < 6 else [])
    v = [R[i, l, max(a - 5, 0):a + 6].max() for l in lanes]; n += 1
    if min(v) < .05: weak.append((d.image[i], int(d["sample"][i]), d.answer[i], PATTERNS[k], [round(float(x), 3) for x in v]))
neg = R[(d.n_clones == 0).to_numpy()][:, 1:].max((1, 2))
print(f"{len(d)} samples, {d.image.nunique()} gels; answer/flag/count mismatches: {bad_flags}")
print(f"{n} labelled bands; {len(weak)} not clearly visible where the label puts them:"); [print("  ", *w) for w in weak]
print(f"negatives: {(neg > .12).sum()} of {len(neg)} with a band-like response (max {neg.max():.3f})")
