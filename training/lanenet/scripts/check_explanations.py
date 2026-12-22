"""Are the removal maps faithful? Validation fold 0, read by a network that never saw it.

For correctly read clones: do the maps single out the lanes that define the clone,
at the height of the labelled band - and does an untrained network fail the same test?
"""
import argparse, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
from ife import explain as ex
from ife.data import PROCESSED, band_rows, load_manifest, load_strip_manifest, load_strips
from ife.labels import PATTERNS
from ife.model import build
from ife.predict import Classifier
from ife.train import device


def samples(n, seed=0):
    r = np.random.default_rng(seed); d = load_manifest(); X = np.load(PROCESSED / "crops.npy", mmap_mode="r"); B = band_rows(d)
    ix = np.sort(r.choice(np.flatnonzero((d.fold == 0) & (d.n_clones > 0)), n, False)); Y = d[PATTERNS].to_numpy(bool)
    yield "gel", [(X[i], Y[i], B[i] - ex.OFF_Y) for i in ix]
    s = load_strip_manifest(); ix = np.sort(r.choice(np.flatnonzero((s.fold == 0) & (s.label > 0) & s.YY1.notna()), n, False)); m = np.zeros(len(s), bool); m[ix] = True; S = load_strips(m, s)
    yield "strip", [(x.permute(1, 2, 0).numpy(), y.numpy() > 0, b.numpy() - ex.OFF_Y) for x, y, b in zip(S.x, S.y, S.band)]


def check(clf, kind, items, force=False):
    lane_ok, row_ok, strength, gap, elp, n = [], [], [], [], [], 0
    for x, y, band in items:
        if force:                                     # untrained control: map the true patterns whatever the score
            keep, ex.SHOW_ABOVE = ex.SHOW_ABOVE, 0.0
        e = ex.explain(clf, x, kind)
        if force:
            ex.SHOW_ABOVE = keep
        for k in np.flatnonzero(y):
            if k not in e.loss or (not force and e.prob[k] < .5):
                continue
            eff = ex.lane_effects(e, k); want = ex.expected_lanes(k); by = {d["lane"]: d for d in eff}
            top = [d["lane"] for d in eff if d["lane"] != "ELP"][:len(want)]
            lane_ok.append(set(top) == set(want)); best = max((by[l] for l in want), key=lambda d: d["loss"])
            row_ok.append(abs(best["row"] - band[k]) <= ex.WINDOW[kind] / 2 + ex.STEP / 2); strength.append(best["loss"]); gap.append(by["gap"]["loss"]); elp.append(by["ELP"]["loss"])
    return dict(clones=len(lane_ok), right_lanes=np.mean(lane_ok), right_height=np.mean(row_ok), score_lost_at_band=np.median(strength), score_lost_ELP=np.median(elp), score_lost_gaps=np.median(gap), gaps_worst=np.max(gap))


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--run", default="both_v2"); a.add_argument("--n", type=int, default=60); a.add_argument("--windows", default=""); a.add_argument("--kind", default="gel,strip"); a = a.parse_args()
    clf = Classifier([ROOT / f"runs/{a.run}/fold0_s0/model.pt"], device()); f = lambda r: {k: round(float(v), 3) for k, v in r.items()}
    for kind, items in samples(a.n):
        if kind not in a.kind.split(","):
            continue
        for w in ([int(v) for v in a.windows.split(",")] if a.windows else [ex.WINDOW[kind]]):
            ex.WINDOW[kind] = w; print(kind, "window", w, f(check(clf, kind, items)), flush=True)
        if not a.windows:
            torch.manual_seed(0); rnd = Classifier.of([build("lanenet").to(device()).eval()], device())
            print(kind, "untrained network (control)", f(check(rnd, kind, items, force=True)), flush=True)
