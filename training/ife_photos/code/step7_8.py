"""Step 7: choose the 'healthy' and 'Inconclusive' thresholds.  Step 8: full cross-validation report.
TRAIN only: uses the out-of-fold probabilities of the setting chosen in step 6."""
import json, os
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(B, "out")
y_all = np.load(os.path.join(OUT, "train_features.npz"))["y"]
ch = json.load(open(os.path.join(OUT, "step6_chosen.json")))
CL = np.array(["Negative","IgG-κ","IgG-λ","IgA-κ","IgA-λ","IgM-κ","IgM-λ","Free κ","Free λ","More than one clone"])
SICK = CL[1:]
INC = "Inconclusive"
parts = [(np.array(o["P"]), y_all[o["test"]]) for o in ch["oof"]]
P_all = np.concatenate([p for p, _ in parts]); Y_all = np.concatenate([t for _, t in parts])


def decide(P, t_h, t_type):
    best_sick = SICK[P[:, 1:].argmax(1)]
    p_type = P[:, 1:].max(1)
    out = np.where(P[:, 0] >= t_h, "Negative", np.where(p_type >= t_type, best_sick, INC))
    return out.astype(object)


def rates(y, pred):
    sick, healthy = y != "Negative", y == "Negative"
    ans = pred != INC
    return dict(
        inconclusive=np.mean(~ans), missed=int((sick & (pred == "Negative")).sum()),
        false_alarm=np.mean(np.isin(pred[healthy], SICK)), acc_answered=np.mean(pred[ans] == y[ans]),
        correct=int((pred == y).sum()))


# ---------------- step 7 ----------------
TH = [0.5, 0.6, 0.7, 0.8, 0.85, 0.88, 0.9, 0.92, 0.94, 0.95, 0.97]
TT = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
cands = []
for t_h in TH:
    for t_t in TT:
        r = rates(Y_all, decide(P_all, t_h, t_t)); r.update(t_h=t_h, t_type=t_t); cands.append(r)


def pick(cs):
    ok = [c for c in cs if c["false_alarm"] <= 0.02 and c["inconclusive"] <= 0.05]
    return min(ok, key=lambda c: (c["missed"], c["false_alarm"], -c["correct"]))


plain = pick([c for c in cands if c["t_type"] == 0.0])        # without Inconclusive
withinc = pick(cands)
print("STEP 7 - thresholds (chosen on cross-validation, all 15 test parts pooled; 7578 sick + 3222 healthy tests)")
print("\nwithout Inconclusive (t_type = 0): 'healthy' threshold options")
print("| t_healthy | missed | false alarms | correct |")
for c in [c for c in cands if c["t_type"] == 0.0]:
    print(f"| {c['t_h']} | {c['missed']} | {c['false_alarm']:.2%} | {c['correct']} |")
print(f"-> chosen t_healthy = {plain['t_h']}")
print("\nwith Inconclusive: best combinations that respect the rules")
ok = sorted([c for c in cands if c["false_alarm"] <= 0.02 and c["inconclusive"] <= 0.05],
            key=lambda c: (c["missed"], c["false_alarm"], -c["correct"]))[:8]
print("| t_healthy | t_type | missed | false alarms | inconclusive | accuracy on answered |")
for c in ok:
    print(f"| {c['t_h']} | {c['t_type']} | {c['missed']} | {c['false_alarm']:.2%} | {c['inconclusive']:.2%} | {c['acc_answered']:.4f} |")
print(f"-> chosen t_healthy = {withinc['t_h']}, t_type = {withinc['t_type']}")


# ---------------- step 8 ----------------
def report(t_h, t_t, name):
    per = []
    for P, y in parts:
        pred = decide(P, t_h, t_t)
        sick, said_sick = y != "Negative", np.isin(pred, SICK)
        said_h = pred == "Negative"
        m = dict(
            sensitivity=np.mean(~said_h[sick]),                 # sick not called healthy (Inconclusive = sent to reader)
            specificity=np.mean(said_h[~sick]),
            ppv=(sick & said_sick).sum() / max(said_sick.sum(), 1),
            npv=(~sick & said_h).sum() / max(said_h.sum(), 1),
            accuracy=np.mean(pred == y), coverage=np.mean(pred != INC),
            acc_answered=np.mean(pred[pred != INC] == y[pred != INC]),
            roc_auc=roc_auc_score(sick, 1 - P[:, 0]), pr_auc=average_precision_score(sick, 1 - P[:, 0]))
        rec = [np.mean(pred[y == c] == c) for c in CL]
        prec = [np.mean(y[pred == c] == c) if (pred == c).any() else np.nan for c in CL]
        f1 = [2 * p * r / (p + r) if p + r > 0 else 0 for p, r in zip(prec, rec)]
        m.update(balanced_accuracy=np.mean(rec), macro_f1=np.nanmean(f1), rec=rec, prec=prec, f1=f1)
        per.append(m)
    ms = lambda k: (np.mean([m[k] for m in per]), np.std([m[k] for m in per], ddof=1))
    print(f"\n===== STEP 8 - {name}  (t_healthy={t_h}, t_type={t_t}) - mean ± SD over 15 test parts =====")
    print("| measure | value |")
    for k, label in [("sensitivity", "Sensitivity (sick not called healthy)"), ("specificity", "Specificity"),
                     ("ppv", "PPV / precision (sick)"), ("npv", "NPV"), ("accuracy", "Accuracy"),
                     ("balanced_accuracy", "Balanced accuracy"), ("macro_f1", "Macro-F1"), ("coverage", "Coverage (answered)"),
                     ("acc_answered", "Accuracy on answered"), ("roc_auc", "ROC-AUC sick vs healthy"), ("pr_auc", "PR-AUC")]:
        a, s = ms(k); print(f"| {label} | {a:.4f} ± {s:.4f} |")
    print("| type | precision | recall | F1 |")
    for i, c in enumerate(CL):
        g = lambda k: (np.nanmean([m[k][i] for m in per]), np.nanstd([m[k][i] for m in per], ddof=1))
        print(f"| {c} | {g('prec')[0]:.3f} ± {g('prec')[1]:.3f} | {g('rec')[0]:.3f} ± {g('rec')[1]:.3f} | {g('f1')[0]:.3f} ± {g('f1')[1]:.3f} |")
    pred = decide(P_all, t_h, t_t)
    labs = list(CL) + ([INC] if t_t > 0 else [])
    cm = confusion_matrix(Y_all, pred, labels=labs)[:len(CL)]
    print("confusion (pooled, rows = true, columns = model):")
    print("| true \\ model | " + " | ".join(labs) + " |")
    for c, row in zip(CL, cm):
        print(f"| {c} | " + " | ".join(str(v) for v in row) + " |")
    errs = [(t, p) for t, p in zip(Y_all, pred) if t != p and p != INC]
    from collections import Counter
    print("most common errors:", Counter(f"{t} -> {p}" for t, p in errs).most_common(6))
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    norm = cm / cm.sum(1, keepdims=True)
    ax.imshow(norm, cmap="Purples", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="white" if norm[i, j] > .5 else "black")
    ax.set_xticks(range(len(labs)), labs, rotation=45, ha="right"); ax.set_yticks(range(len(CL)), CL)
    ax.set_xlabel("model"); ax.set_ylabel("true"); ax.set_title(f"Cross-validation confusion matrix - {name}")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"step8_confusion_{'inc' if t_t > 0 else 'plain'}.png"), dpi=120)
    return per


report(plain["t_h"], 0.0, "without Inconclusive")
report(withinc["t_h"], withinc["t_type"], "with Inconclusive")
json.dump({"C": ch["chosen"]["C"], "class_weight": ch["chosen"]["cw"], "t_healthy_plain": plain["t_h"],
           "t_healthy": withinc["t_h"], "t_type": withinc["t_type"]}, open(os.path.join(OUT, "step7_thresholds.json"), "w"), indent=1)


# ---- by photo quality (pooled over the 15 test parts) ----
d_all = np.load(os.path.join(OUT, "train_features.npz"))
qual = d_all["quality"]
Q_all = np.concatenate([qual[o["test"]] for o in ch["oof"]])
for name, th, tt in (("without Inconclusive", plain["t_h"], 0.0), ("with Inconclusive", withinc["t_h"], withinc["t_type"])):
    pred = decide(P_all, th, tt)
    print(f"\nby photo quality - {name}")
    print("| quality | tests | missed sick | false alarms | Inconclusive | accuracy on answered |")
    for q in ("good", "medium", "poor"):
        m = Q_all == q
        r = rates(Y_all[m], pred[m])
        print(f"| {q} | {m.sum()} | {r['missed']} | {r['false_alarm']:.2%} | {r['inconclusive']:.2%} | {r['acc_answered']:.4f} |")
