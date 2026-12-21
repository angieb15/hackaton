"""Step 9: ONE final test on the separate TEST photos. Settings fixed in steps 3-7; nothing is changed after this.
1. fingerprint check  2. final model = all 400 train photos  3. the app's way: find sheet, cut, measure
4. predict ONCE, then read the answers  5. metrics with bootstrap 95% CI, by photo quality."""
import csv, json, os, subprocess, sys, warnings, collections
import numpy as np, cv2, joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, confusion_matrix
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import align as AL, features3 as F

TEST = sys.argv[1]
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(B, "out")
CL = np.array(["Negative", "IgG-κ", "IgG-λ", "IgA-κ", "IgA-λ", "IgM-κ", "IgM-λ", "Free κ", "Free λ", "More than one clone"])
SICK, INC = CL[1:], "Inconclusive"
T_H, T_T = 0.9, 0.3                                   # step 7

ok = subprocess.run(f"cd '{TEST}' && sha256sum $(ls | sort) | diff -q - ../test_fingerprint.sha256", shell=True).returncode == 0
print("test fingerprint unchanged:", ok); assert ok

d = np.load(os.path.join(OUT, "train_features.npz"))
m = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=5000))
with warnings.catch_warnings():
    warnings.simplefilter("ignore"); m.fit(d["X"], d["y"])
order = [list(m.classes_).index(c) for c in CL]
print(f"final model: C=0.01, no balancing, trained on {len(d['y'])} samples from 400 photos")

z = np.load(os.path.join(OUT, "align_template.npz"))
Tm = {0.25: z["t25"], 0.5: z["t50"]}; CAN = z["canon"].reshape(9, 4, 2)
MK = {ds: AL.sheet_mask(z["canon"], Tm[ds].shape, ds) for ds in Tm}
photos = sorted(f for f in os.listdir(TEST) if f.endswith(".jpg"))
X, keys, err_cut = [], [], {}
for f in photos:                                       # 1) measure WITHOUT looking at any answer
    ph = cv2.imread(os.path.join(TEST, f)); M, cc = AL.find(ph, Tm, MK)
    for k in range(1, 10):
        X.append(F.features(F.cut(ph, M, CAN[k - 1]))); keys.append((f, k))
        err_cut[(f, k)] = M
P = m.predict_proba(np.stack(X))[:, order]


def decide(P, th, tt):
    best = SICK[P[:, 1:].argmax(1)]; pt = P[:, 1:].max(1)
    return np.where(P[:, 0] >= th, "Negative", np.where(pt >= tt, best, INC)).astype(object)


pred = {"without Inconclusive": decide(P, T_H, 0.0), "with Inconclusive": decide(P, T_H, T_T)}
json.dump({"keys": keys, "P": P.tolist(), **{k: v.tolist() for k, v in pred.items()}}, open(os.path.join(OUT, "step9_predictions.json"), "w"))
print(f"predictions saved for {len(keys)} samples - now reading the answers")

# 2) only now: the answers
rows = {(r["image"], int(r["sample"])): r for r in csv.DictReader(open(os.path.join(TEST, "answers.csv"), encoding="utf-8-sig"))}
R = [rows[k] for k in keys]
y = np.array([r["answer"] if r["answer"] in CL else "More than one clone" for r in R])
qual = np.array([r["quality"] for r in R])
cut = np.array([np.abs(cv2.transform(CAN[k - 1][None], err_cut[(f, k)])[0] -
                       np.float32([list(map(float, x.split())) for x in rows[(f, k)]["sample_quad"].split(";")])).max() for f, k in keys])
print(f"test: {len(y)} samples ({(y != 'Negative').sum()} sick, {(y == 'Negative').sum()} healthy); "
      f"cut vs true corners: median {np.median(cut):.2f}px, max {cut.max():.2f}px")


def metrics(y, p, P):
    sick, said_h, said_s, ans = y != "Negative", p == "Negative", np.isin(p, SICK), p != INC
    rec = {c: np.mean(p[y == c] == c) if (y == c).any() else np.nan for c in CL}
    prec = {c: np.mean(y[p == c] == c) if (p == c).any() else np.nan for c in CL}
    f1 = {c: 2 * prec[c] * rec[c] / (prec[c] + rec[c]) if (prec[c] + rec[c]) > 0 else 0 for c in CL}
    return dict(sensitivity=np.mean(~said_h[sick]), specificity=np.mean(said_h[~sick]), ppv=(sick & said_s).sum() / max(said_s.sum(), 1),
                npv=(~sick & said_h).sum() / max(said_h.sum(), 1), false_alarm=np.mean(said_s[~sick]), missed=int((sick & said_h).sum()),
                accuracy=np.mean(p == y), balanced_accuracy=np.nanmean(list(rec.values())), macro_f1=np.nanmean(list(f1.values())),
                coverage=np.mean(ans), acc_answered=np.mean(p[ans] == y[ans]),
                roc_auc=roc_auc_score(sick, 1 - P[:, 0]) if 0 < sick.mean() < 1 else np.nan, rec=rec, prec=prec, f1=f1)


rng = np.random.default_rng(0); res = {}
photo_of = np.array([k[0] for k in keys]); uph = np.unique(photo_of); idx_of = {u: np.where(photo_of == u)[0] for u in uph}
for name, p in pred.items():
    mm = metrics(y, p, P)
    boots = []
    for _ in range(1000):                              # bootstrap by PHOTO (samples of one photo stay together)
        i = np.concatenate([idx_of[u] for u in rng.choice(uph, len(uph))])
        boots.append(metrics(y[i], p[i], P[i]))
    ci = lambda k: np.nanpercentile([b[k] for b in boots], [2.5, 97.5])
    print(f"\n===== TEST - {name} (t_healthy={T_H}" + (f", t_type={T_T}" if "with " in name else "") + ") =====")
    print("| measure | value | 95% CI |")
    for k, lab in [("sensitivity", "Sensitivity"), ("specificity", "Specificity"), ("ppv", "PPV / precision"), ("npv", "NPV"),
                   ("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced accuracy"), ("macro_f1", "Macro-F1"),
                   ("coverage", "Coverage"), ("acc_answered", "Accuracy on answered"), ("roc_auc", "ROC-AUC")]:
        lo, hi = ci(k); print(f"| {lab} | {mm[k]:.4f} | {lo:.3f}-{hi:.3f} |")
    print(f"missed sick: {mm['missed']}   false alarms: {mm['false_alarm']:.2%}   inconclusive: {1 - mm['coverage']:.2%}")
    print("| type | n | precision | recall | F1 |")
    for c in CL:
        print(f"| {c} | {(y == c).sum()} | {mm['prec'][c]:.3f} | {mm['rec'][c]:.3f} | {mm['f1'][c]:.3f} |")
    labs = list(CL) + ([INC] if "with " in name else [])
    cm = confusion_matrix(y, p, labels=labs)[:len(CL)]
    print("| true \\ model | " + " | ".join(labs) + " |")
    for c, row in zip(CL, cm):
        print(f"| {c} | " + " | ".join(str(v) for v in row) + " |")
    print("| quality | n | missed | false alarms | inconclusive | accuracy on answered |")
    for q in ("good", "medium", "poor"):
        k = qual == q; mq = metrics(y[k], p[k], P[k])
        print(f"| {q} | {k.sum()} | {mq['missed']} | {mq['false_alarm']:.2%} | {1 - mq['coverage']:.2%} | {mq['acc_answered']:.4f} |")
    print("errors (photo #sample, true answer, quality -> model, P(healthy), top P):")
    for kk, t, pp, r, pr in zip(keys, y, p, R, P):
        if t != pp:
            print(f"   {kk[0]} #{kk[1]}  {r['answer']} ({r['quality']}) -> {pp}   P(healthy)={pr[0]:.2f} max={pr.max():.2f}")
    res[name] = {k: v for k, v in mm.items()}

sc, lr = m.named_steps["standardscaler"], m.named_steps["logisticregression"]
joblib.dump({"mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(), "coef": lr.coef_[order].tolist(),
             "intercept": lr.intercept_[order].tolist(), "classes": CL.tolist(), "C": 0.01, "class_weight": None,
             "t_healthy": T_H, "t_type": T_T}, os.path.join(OUT, "final_model.joblib"))
json.dump(res, open(os.path.join(OUT, "step9_test.json"), "w"), indent=1, default=float, ensure_ascii=False)
print("\nsaved: out/final_model.joblib, out/step9_test.json")
