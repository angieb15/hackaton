"""Step 9: one final test on the LOCKED validation set. Nothing is changed after this."""
import csv, hashlib, json, os, subprocess, sys, warnings
from collections import Counter
import cv2, numpy as np, joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(__file__))
from features2 import features_compact as features, cut
from step7_8 import CL, SICK, INC, decide

B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, OUT = os.path.join(B, "data"), os.path.join(B, "out")
VAL = os.path.join(DATA, "LOCKED_val")

# 1. the validation set is unchanged since step 2
ok = subprocess.run(f"cd '{VAL}' && find . -type f | sort | xargs sha256sum | diff -q - ../val_fingerprint.sha256",
                    shell=True).returncode == 0
print("validation fingerprint unchanged since step 2:", ok)
assert ok

# 2. final model: all TRAIN gels, settings fixed in steps 6-7
cfg = json.load(open(os.path.join(OUT, "step7_thresholds.json")))
d = np.load(os.path.join(OUT, "train_features.npz"))
m = make_pipeline(StandardScaler(), LogisticRegression(C=cfg["C"], class_weight="balanced", max_iter=5000))
with warnings.catch_warnings():
    warnings.simplefilter("ignore"); m.fit(d["X"], d["y"])
order = [list(m.classes_).index(c) for c in CL]
print(f"final model: C={cfg['C']}, balanced, trained on {len(d['y'])} train samples")

# 3. measure the validation samples (first and only time)
rows = list(csv.DictReader(open(os.path.join(VAL, "val_answers.csv"))))
_sh = {}
def _sheet(f):
    if f not in _sh: _sh[f] = cv2.imread(os.path.join(VAL, f))
    return _sh[f]
Xv = np.stack([features(cut(_sheet(r["image"]), r["sample"])) for r in rows])
yv = np.array([r["cls"] for r in rows])
P = m.predict_proba(Xv)[:, order]
print(f"validation samples: {len(yv)} ({(yv != 'Negative').sum()} sick, {(yv == 'Negative').sum()} healthy)")

rng = np.random.default_rng(0)


def metrics(y, pred, P):
    sick, said_h, said_s = y != "Negative", pred == "Negative", np.isin(pred, SICK)
    ans = pred != INC
    rec = {c: np.mean(pred[y == c] == c) for c in CL}
    prec = {c: (np.mean(y[pred == c] == c) if (pred == c).any() else np.nan) for c in CL}
    f1 = {c: (2 * prec[c] * rec[c] / (prec[c] + rec[c]) if prec[c] + rec[c] > 0 else 0) for c in CL}
    return dict(sensitivity=np.mean(~said_h[sick]), specificity=np.mean(said_h[~sick]),
                false_alarm=np.mean(said_s[~sick]), missed=int((sick & said_h).sum()),
                ppv=(sick & said_s).sum() / max(said_s.sum(), 1), npv=(~sick & said_h).sum() / max(said_h.sum(), 1),
                accuracy=np.mean(pred == y), balanced_accuracy=np.mean(list(rec.values())),
                macro_f1=np.nanmean(list(f1.values())), coverage=np.mean(ans), acc_answered=np.mean(pred[ans] == y[ans]),
                roc_auc=roc_auc_score(sick, 1 - P[:, 0]), rec=rec, prec=prec, f1=f1)


results = {}
for name, th, tt in (("without Inconclusive", cfg["t_healthy_plain"], 0.0), ("with Inconclusive", cfg["t_healthy"], cfg["t_type"])):
    pred = decide(P, th, tt)
    mm = metrics(yv, pred, P)
    boots = []
    for _ in range(1000):                      # bootstrap 95% confidence intervals
        i = rng.integers(0, len(yv), len(yv))
        boots.append(metrics(yv[i], pred[i], P[i]))
    ci = lambda k: np.nanpercentile([b[k] for b in boots], [2.5, 97.5])
    print(f"\n===== VALIDATION - {name} (t_healthy={th}, t_type={tt}) =====")
    print("| measure | value | 95% CI |")
    for k, lab in [("sensitivity", "Sensitivity"), ("specificity", "Specificity"), ("ppv", "PPV / precision"), ("npv", "NPV"),
                   ("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced accuracy"), ("macro_f1", "Macro-F1"),
                   ("coverage", "Coverage"), ("acc_answered", "Accuracy on answered"), ("roc_auc", "ROC-AUC")]:
        lo, hi = ci(k); print(f"| {lab} | {mm[k]:.4f} | {lo:.3f}-{hi:.3f} |")
    print(f"missed sick: {mm['missed']}   false alarms: {mm['false_alarm']:.2%}   inconclusive: {1 - mm['coverage']:.2%}")
    print("| type | n | precision | recall | F1 |")
    for c in CL:
        print(f"| {c} | {(yv == c).sum()} | {mm['prec'][c]:.3f} | {mm['rec'][c]:.3f} | {mm['f1'][c]:.3f} |")
    labs = list(CL) + ([INC] if tt > 0 else [])
    cm = confusion_matrix(yv, pred, labels=labs)[:len(CL)]
    print("| true \\ model | " + " | ".join(labs) + " |")
    for c, row in zip(CL, cm):
        print(f"| {c} | " + " | ".join(str(v) for v in row) + " |")
    print("errors (file, true, model, P(healthy), top P):")
    for r, t, p, pp in zip(rows, yv, pred, P):
        if t != p and p != INC:
            print(f"   {r['image'] + ' #' + r['sample'] + ' (' + r['answer'] + ')'}  {t} -> {p}   P(healthy)={pp[0]:.2f}  max={pp.max():.2f}")
    results[name] = {k: (v if not isinstance(v, (np.floating, np.integer)) else float(v)) for k, v in mm.items()}

# 4. save: plain numbers, loads with any library version
sc, lr = m.named_steps["standardscaler"], m.named_steps["logisticregression"]
joblib.dump({"mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(), "coef": lr.coef_[order].tolist(),
             "intercept": lr.intercept_[order].tolist(), "classes": CL.tolist(), **cfg},
            os.path.join(OUT, "final_model.joblib"))
json.dump(results, open(os.path.join(OUT, "step9_validation.json"), "w"), indent=1, default=float)
print("\nsaved: out/final_model.joblib, out/step9_validation.json")
