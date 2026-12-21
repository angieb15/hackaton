"""Step 6: choose C and class balancing by cross-validation (TRAIN only)."""
import json, os, time, warnings
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(B, "out")
d = np.load(os.path.join(OUT, "train_features.npz"))
X, y = d["X"], d["y"]
folds = json.load(open(os.path.join(OUT, "step5_folds.json")))["folds"]
CLASSES = ["Negative", "IgG-κ", "IgG-λ", "IgA-κ", "IgA-λ", "IgM-κ", "IgM-λ", "Free κ", "Free λ", "More than one clone"]
GRID = [(C, cw) for C in (0.01, 0.05, 0.1, 0.5) for cw in (None, "balanced")]


def run(C, cw, f):
    tr, te = np.array(f["train"]), np.array(f["test"])
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight=cw, max_iter=5000))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = time.time(); m.fit(X[tr], y[tr]); secs = time.time() - t
    P = m.predict_proba(X[te])
    order = [list(m.classes_).index(c) for c in CLASSES]
    P = P[:, order]
    pred = np.array(CLASSES)[P.argmax(1)]
    ptr = m.predict(X[tr])
    sick, said = y[te] != "Negative", pred != "Negative"
    return dict(C=C, cw=str(cw), rep=f["repeat"], fold=f["fold"], secs=secs, test=te.tolist(), P=P.tolist(),
                macro_recall=recall_score(y[te], pred, labels=CLASSES, average="macro", zero_division=0),
                macro_f1=f1_score(y[te], pred, labels=CLASSES, average="macro", zero_division=0),
                train_macro_recall=recall_score(y[tr], ptr, labels=CLASSES, average="macro", zero_division=0),
                accuracy=float(np.mean(pred == y[te])),
                sensitivity=float(np.mean(said[sick])), false_alarm=float(np.mean(said[~sick])),
                missed=int((sick & ~said).sum()))


if __name__ == "__main__":
    t0 = time.time()
    res = Parallel(n_jobs=4)(delayed(run)(C, cw, f) for C, cw in GRID for f in folds)
    print(f"{len(res)} trainings in {time.time() - t0:.0f}s\n")
    print("| C | class balance | macro-recall | macro-F1 | accuracy | sensitivity | false alarms | missed (of 7578) | train macro-recall (gap) | sec/fit |")
    summary = []
    for C, cw in GRID:
        r = [x for x in res if x["C"] == C and x["cw"] == str(cw)]
        g = lambda k: np.array([x[k] for x in r])
        s = dict(C=C, cw=str(cw), mr=g("macro_recall").mean(), mr_sd=g("macro_recall").std(ddof=1))
        summary.append(s)
        print(f"| {C} | {'balanced' if cw else 'none'} | {s['mr']:.4f} ± {s['mr_sd']:.4f} | "
              f"{g('macro_f1').mean():.4f} ± {g('macro_f1').std(ddof=1):.4f} | {g('accuracy').mean():.4f} | "
              f"{g('sensitivity').mean():.4f} | {g('false_alarm').mean():.2%} | {g('missed').sum()} | "
              f"{g('train_macro_recall').mean():.4f} ({g('train_macro_recall').mean() - s['mr']:+.4f}) | {g('secs').mean():.1f} |")
    # rule from step 4: best mean macro-recall; tie (gap < sd) -> simpler (smaller C, no balancing first)
    best = max(summary, key=lambda s: s["mr"])
    simpler_first = sorted(summary, key=lambda s: (s["C"], s["cw"] != "None"))
    chosen = next(s for s in simpler_first if best["mr"] - s["mr"] < best["mr_sd"])
    print(f"\nbest mean: C={best['C']} balance={best['cw']}  macro-recall {best['mr']:.4f} ± {best['mr_sd']:.4f}")
    print(f"chosen by the step-4 rule (simplest within one SD of the best): C={chosen['C']} balance={chosen['cw']}  "
          f"macro-recall {chosen['mr']:.4f}")
    # per-type recall of the chosen setting, pooled over the 15 test parts
    r = [x for x in res if x["C"] == chosen["C"] and x["cw"] == chosen["cw"]]
    yt = np.concatenate([y[x["test"]] for x in r]); pp = np.concatenate([np.array(CLASSES)[np.array(x["P"]).argmax(1)] for x in r])
    print("\nrecall per type (chosen setting, all 15 test parts together):")
    for c in CLASSES:
        k = yt == c
        print(f"  {c:12s} {np.mean(pp[k] == c):.3f}  (n={k.sum()})")
    json.dump({"chosen": chosen, "best": best, "oof": [{k: x[k] for k in ("rep", "fold", "test", "P")} for x in r]},
              open(os.path.join(OUT, "step6_chosen.json"), "w"))
