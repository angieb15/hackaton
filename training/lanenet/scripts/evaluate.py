"""Evaluation on both sources.

  oof NAME      cross-validated results on development data (all 5 folds needed)
  final NAME    freeze the 5 fold models as the ensemble; choose the referral threshold on OOF data only
  test          locked test sets: gels (given positions + end-to-end from the raw photo) and strips
"""
import argparse, json, shutil, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
import cv2, numpy as np, pandas as pd
from ife.paths import DATA
from ife.data import PROCESSED, TEST_FOLD, load_manifest, load_strip_manifest, load_strips
from ife.labels import PATTERNS, decode
from ife.metrics import bootstrap_ci, per_pattern, summarise
FINAL = ROOT / "models/ife"
MAN = {"gels": (load_manifest, "image"), "strips": (load_strip_manifest, "group")}


def correct(P, y):
    return ((P >= .5) == y.astype(bool)).all(1)


def conf1(P):
    return (np.abs(P - .5) * 2).min(1)


def report(title, P, D, unit, conf, tau=None, errors=20):
    y = D[PATTERNS].to_numpy(bool); s = summarise(P, y); ok = correct(P, y); lo, hi = bootstrap_ci(ok, D[unit].to_numpy())
    print(f"\n=== {title} (n={len(D)})\nwhole answer correct {ok.mean():.2%} [95% CI {lo:.2%}-{hi:.2%}], {(~ok).sum()} errors | "
          + "  ".join(f"{k}={s[k]:.4f}" for k in ("macro_f1", "mAP", "sens_any", "spec_any")))
    print(per_pattern(P, y).round(3).to_string(index=False))
    if tau is not None:
        r = conf < tau; s.update(referred=float(r.mean()), errors_not_referred=int((~ok & ~r).sum()), accuracy_not_referred=float(ok[~r].mean()))
        miss = y.any(1) & ~(P >= .5).any(1)
        print(f"referral at confidence<{tau}: {r.mean():.1%} referred; the rest is {ok[~r].mean():.2%} correct ({(~ok & ~r).sum()} errors); abnormal called negative and NOT referred: {(miss & ~r).sum()}")
    for i in np.flatnonzero(~ok)[:errors]:
        r = D.iloc[i]; print(f"  x {r.get('PATH', r.get('path'))} {'#' + str(r['sample']) if 'sample' in D else ''} truth={r.answer} | pred={decode(P[i] >= .5)} | conf={conf[i]:.2f}")
    return {**s, "ci": [lo, hi]}


def oof(name):
    out = {}
    for k, (man, _) in MAN.items():
        d = man(); P = np.full((len(d), 8), np.nan); cf = {"transplant": [], "erase": []}
        for f in range(5):
            z = np.load(ROOT / f"runs/{name}/fold{f}_s0/val.npz"); ix = np.flatnonzero(d.fold == f)
            assert np.array_equal(z[f"{k}_y"], d.loc[ix, PATTERNS].to_numpy(np.float32)); P[ix] = z[f"{k}_prob"]
            pos = z[f"{k}_y"][z[f"{k}_y"].any(1)]
            cf["transplant"].append(correct(z[f"{k}_transplant"], pos)); cf["erase"].append(~(z[f"{k}_erase"] >= .5).any(1))
        m = (d.fold != TEST_FOLD).to_numpy(); out[k] = (P[m], d[m].reset_index(drop=True), {a: float(np.concatenate(b).mean()) for a, b in cf.items()})
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("cmd", choices=["oof", "final", "test"]); a.add_argument("name", nargs="?"); a = a.parse_args()
    if a.cmd != "test":
        O = oof(a.name); summary = {}
        for k, (P, D, cf) in O.items():
            c = conf1(P); summary[k] = report(f"out-of-fold {a.name} on {k}", P, D, MAN[k][1], c, .5, 0); ok = correct(P, D[PATTERNS].to_numpy())
            print("counterfactuals (answer follows the band):", {n: round(v, 4) for n, v in cf.items()}); summary[k]["counterfactuals"] = cf
            print("referral trade-off:", " | ".join(f"<{t}: {np.mean(c < t):.1%} referred, {(~ok & (c >= t)).sum()} errors left" for t in (.2, .4, .5, .6, .7, .8)))
        if a.cmd == "final":
            FINAL.mkdir(parents=True, exist_ok=True)
            for f in range(5):
                shutil.copy(ROOT / f"runs/{a.name}/fold{f}_s0/model.pt", FINAL / f"member{f}.pt")
            # smallest threshold leaving <=0.25% silent errors on the harder source
            P, D, _ = O["strips"]; c, ok = conf1(P), correct(P, D[PATTERNS].to_numpy())
            tau = next((t for t in np.arange(.2, .91, .05) if (~ok & (c >= t)).sum() / len(ok) <= .0025), .9)
            (FINAL / "config.json").write_text(json.dumps(dict(source=a.name, refer_below=round(float(tau), 2), max_residual_px=6.0, min_marks=12, oof=summary), indent=1, default=float))
            print("\nfrozen: refer_below =", round(float(tau), 2))
    else:
        from ife.predict import Reader, confidence
        from ife.train import device
        r = Reader(dev=device()); res = {}
        d = load_manifest(); D = d[d.fold == TEST_FOLD].reset_index(); P, _ = r.clf(np.load(PROCESSED / "crops.npy", mmap_mode="r")[D["index"]])
        res["gels"] = report("LOCKED TEST gels, given positions", P.mean(0), D, "image", confidence(P), r.tau)
        E = []
        for (im, p), g in D.groupby(["image", "path"], sort=False):
            df, _ = r.read(cv2.cvtColor(cv2.imread(str(DATA / "raw" / p)), cv2.COLOR_BGR2RGB), im); df = pd.DataFrame(df); assert (df["sample"].to_numpy() == g["sample"].to_numpy()).all(); E.append(df)
        E = pd.concat(E, ignore_index=True)
        res["gels_end_to_end"] = report("LOCKED TEST gels, end-to-end from raw photo", E[PATTERNS].to_numpy(float), D, "image", E.confidence.to_numpy(), r.tau)
        print("referral reasons:", E.reason[E.refer].value_counts().to_dict())
        s = load_strip_manifest(); S = load_strips((s.fold == TEST_FOLD).to_numpy(), s); Q, _ = r.clf(S.x.permute(0, 2, 3, 1).numpy())
        res["strips"] = report("LOCKED TEST strips", Q.mean(0), S.meta, "group", confidence(Q), r.tau, 40)
        (ROOT / "training/lanenet/reports").mkdir(exist_ok=True); (ROOT / "training/lanenet/reports/test_metrics.json").write_text(json.dumps(res, indent=1, default=float))
        pd.concat([E.assign(source="gels", truth=D.answer), pd.DataFrame(dict(source="strips", image=S.meta.PATH, answer=[decode(q >= .5) for q in Q.mean(0)], confidence=confidence(Q).round(3), refer=confidence(Q) < r.tau, truth=S.meta.answer))]).to_csv(ROOT / "training/lanenet/reports/test_predictions.csv", index=False)
