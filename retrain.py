"""
Controlled, semi-automatic model updates ("learning loop").

How it works
------------
1. Every interpreted scan with a verified final diagnosis (status "done") is
   a new labelled example from OUR lab.
2. A fixed ~20% of them (chosen by a hash of the scan id, so it never changes)
   form the GOLD TEST SET. Models never train on it - it is only used to
   compare models fairly.
3. When enough new verified gels have accumulated (threshold, default 200),
   a CANDIDATE model is trained automatically in the background: the five
   networks shipped with the app are adapted to our lab's verified gels (cases
   where human and computer disagreed get extra weight - they teach the most).
   What the networks already know is protected, see ife/finetune.py.
4. Candidate and active model are both scored on the gold test set.
   The system RECOMMENDS approval only if the candidate is at least as
   accurate AND does not miss more monoclonal cases.
5. Nothing changes until a lab manager approves (name is recorded).
   Every version is kept: rollback to any earlier version is one click.
   Each scan records which model version produced the computer's answer.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections import Counter

import cv2
import numpy as np
import torch

import model as engine
from ife.finetune import finetune
from model import ANTIBODIES, KEYS, N_BASE, SHIPPED, GelModel
from store import split_abs

GOLD_EVERY = 5               # 1 in 5 verified gels -> gold test set (20%)
MIN_TRAIN = 10               # fewer verified gels than this cannot teach anything
MIN_GOLD = 30                # below this the comparison is not statistically reliable
DISAGREE_WEIGHT = 3.0        # extra weight for cases the computer got wrong
DEFAULT_THRESHOLD = 200
BASE_TRIGGER = "Original model shipped with the app"


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def is_gold(scan_id: str) -> bool:
    return int(hashlib.md5(scan_id.encode()).hexdigest(), 16) % GOLD_EVERY == 0


def final_antibodies(r):
    """The verified answer as a list of (heavy, light), or None when it cannot teach the model
    (borderline, a chain that was not seen, "more than one" without saying which)."""
    label = r.get("final_label")
    if label == "negative":
        return []
    if label in KEYS:
        return [ANTIBODIES[KEYS.index(label)]]
    abs_ = split_abs(r.get("final_antibodies"))
    return abs_ if label == "biclonal" and len(abs_) > 1 and all(a in ANTIBODIES for a in abs_) else None


def verified(rows):
    """Records usable for learning: interpreted, with a final diagnosis the model can express."""
    # an inconclusive comparison is not a reliable answer - not used for training
    return [r for r in rows if r.get("status") == "done" and r.get("verdict") != "inconclusive"
            and final_antibodies(r) is not None]


def _targets(rows):
    y = np.zeros((len(rows), len(ANTIBODIES)), np.float32)
    for i, r in enumerate(rows):
        for a in final_antibodies(r):
            y[i, ANTIBODIES.index(a)] = 1
    return y


def evaluate(gm: GelModel | None, crops, rows) -> dict | None:
    """Right = every antibody of the final diagnosis named, and nothing else."""
    if gm is None or not rows:
        return None
    y = [final_antibodies(r) for r in rows]
    res = [x for i in range(0, len(crops), 32) for x in gm.read(crops[i:i + 32])]
    ok = np.array([x.label != "review" and set(x.antibodies) == set(t) for x, t in zip(res, y)])
    true = [engine.label_of(t) for t in y]
    per_class = {c: {"n": true.count(c), "recall": round(float(ok[[t == c for t in true]].mean()), 3)} for c in sorted(set(true))}
    return {
        "n": len(y),
        "accuracy": round(float(ok.mean()), 4),
        "missed_positive": sum(bool(t) and x.label == "negative" for x, t in zip(res, y)),   # most dangerous error
        "false_positive": sum(not t and x.label not in ("negative", "review") for x, t in zip(res, y)),
        "unclear": sum(x.label == "review" for x in res),
        "per_class": per_class,
        "errors": Counter(f"{t}→{x.label}" for x, t, k in zip(res, true, ok) if not k).most_common(8),
    }


class ModelManager:
    def __init__(self, data_dir: str, store, crop_of):
        """crop_of(row) -> the picture the networks receive for this record, or None."""
        self.dir = os.path.join(data_dir, "models")
        os.makedirs(self.dir, exist_ok=True)
        self.reg_path = os.path.join(self.dir, "registry.json")
        self.crop_of = crop_of
        self._other = (None, None)               # last version loaded besides the active one
        self.store = store
        self.lock = threading.Lock()
        self.state = {"running": False, "stage": "", "progress": 0.0, "error": "", "trigger": ""}
        self.reg = self._load_registry()
        self.model = self._load(self.reg["active"])

    # ------------------------------------------------------------ registry
    def _load_registry(self):
        reg = {"active": SHIPPED, "threshold": DEFAULT_THRESHOLD, "versions": []}
        if os.path.exists(self.reg_path):
            with open(self.reg_path, encoding="utf-8") as f:
                reg = json.load(f)
        if not any(v["version"] == SHIPPED for v in reg["versions"]):
            # first start with this model: versions of an earlier engine stay in the list, but cannot run any more
            for v in reg["versions"]:
                v["status"] = "rejected" if v["status"] == "rejected" else "superseded"
                v["notes"] = v.get("notes") or f"Earlier engine, replaced by {SHIPPED}"
            reg["versions"].append({
                "version": SHIPPED, "file": None, "status": "active", "created_at": now(),
                "n_base": N_BASE, "n_lab": 0, "lab_ids": [], "trigger": BASE_TRIGGER, "approved_by": "",
                "approved_at": "", "metrics": None, "notes": ""})
            reg["active"] = SHIPPED
            self._save(reg)
        return reg

    def _save(self, reg=None):
        tmp = self.reg_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(reg or self.reg, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.reg_path)

    def _version(self, v):
        return next((x for x in self.reg["versions"] if x["version"] == v), None)

    def _load(self, v):
        info = self._version(v)
        if not info or info["status"] == "superseded" and not str(info.get("file", "")).endswith(".pt"):
            return None
        return GelModel.load(os.path.join(self.dir, info["file"]) if info["file"] else None)

    def get(self, version):
        """The model that gave an earlier answer (its evidence must come from the same networks)."""
        if version == self.active:
            return self.model
        with self.lock:
            if self._other[0] != version:
                self._other = (version, self._load(version))
            return self._other[1]

    @property
    def active(self):
        return self.reg["active"]

    # ------------------------------------------------------------ data
    def _crops(self, rows, progress_from, progress_to):
        out = []
        for i, r in enumerate(rows):
            c = self.crop_of(r)
            if c is not None:
                out.append((c, r))
            self.state["progress"] = progress_from + (progress_to - progress_from) * (i + 1) / len(rows)
        return [c for c, _ in out], [r for _, r in out]

    def counts(self):
        v = verified(self.store.all())
        gold = [r for r in v if is_gold(r["scan_id"])]
        train = [r for r in v if not is_gold(r["scan_id"])]
        last = self.reg["versions"][-1]
        used = set(last.get("lab_ids", []))
        new = [r for r in train if r["scan_id"] not in used]
        return {"verified": len(v), "gold": len(gold), "train": len(train), "new": len(new),
                "threshold": self.reg["threshold"],
                "disagreements": sum(r.get("auto_match") == "no" for r in train)}

    # ------------------------------------------------------------ training
    def pending_candidate(self):
        return next((x for x in self.reg["versions"] if x["status"] == "candidate"), None)

    def maybe_autotrain(self):
        """Called after every verdict: start training by itself when enough new data."""
        c = self.counts()
        if c["new"] >= self.reg["threshold"] and not self.state["running"] and not self.pending_candidate():
            self.start_training(trigger=f"Automatic: {c['new']} new verified gels")

    def start_training(self, trigger="Manual"):
        if self.state["running"]:
            return False
        self.state = {"running": True, "stage": "Starting", "progress": 0.0, "error": "", "trigger": trigger}
        threading.Thread(target=self._train, args=(trigger,), daemon=True).start()
        return True

    def _train(self, trigger):
        try:
            v = verified(self.store.all())
            gold_rows = [r for r in v if is_gold(r["scan_id"])]
            train_rows = [r for r in v if not is_gold(r["scan_id"])]

            self.state["stage"] = "Collecting the verified gels"
            crops, train_rows = self._crops(train_rows, 0.0, 0.08)
            gold, gold_rows = self._crops(gold_rows, 0.08, 0.1)
            if len(crops) < MIN_TRAIN:
                raise RuntimeError(f"At least {MIN_TRAIN} verified gels are needed to train (now {len(crops)})")
            w = np.array([DISAGREE_WEIGHT if r.get("auto_match") == "no" else 1.0 for r in train_rows])

            self.state["stage"] = "Adapting the networks to the lab's gels"
            # always from the shipped networks and all lab gels: errors of earlier versions do not add up
            shipped = self.model if self.active == SHIPPED else GelModel.load()
            if shipped is None:
                raise RuntimeError("The model shipped with the app could not be loaded")
            states = finetune(shipped.states(), np.stack(crops), _targets(train_rows), w, engine._device(),
                              progress=lambda f: self.state.update(progress=0.1 + 0.8 * f))

            num = 1 + sum(x["version"].startswith("v") for x in self.reg["versions"])
            ver = f"v{num}"
            fn = f"{ver}.pt"
            torch.save({"members": states, "from": SHIPPED}, os.path.join(self.dir, fn))
            cand = GelModel.load(os.path.join(self.dir, fn))

            self.state.update(stage="Comparing with the active model on the fixed test set", progress=0.92)
            m_new, m_old = evaluate(cand, gold, gold_rows), evaluate(self.model, gold, gold_rows)

            with self.lock:
                for x in self.reg["versions"]:
                    if x["status"] == "candidate":
                        x["status"] = "superseded"
                self.reg["versions"].append({
                    "version": ver, "file": fn, "status": "candidate", "created_at": now(),
                    "n_base": N_BASE, "n_lab": len(train_rows), "lab_ids": [r["scan_id"] for r in train_rows],
                    "n_disagreements": int((w > 1).sum()),
                    "lab_classes": dict(Counter(engine.label_of(final_antibodies(r)) for r in train_rows)),
                    "trigger": trigger, "compared_with": self.active,
                    "metrics": m_new, "active_metrics": m_old,
                    "recommendation": self._recommend(m_new, m_old),
                    "approved_by": "", "approved_at": "", "notes": "",
                })
                self._save()
            self.state.update(running=False, stage="Done", progress=1.0)
        except Exception as e:                                       # report in the UI
            self.state.update(running=False, stage="Failed", error=str(e))

    @staticmethod
    def _recommend(new, old):
        if new is None:
            return {"ok": False, "level": "warn",
                    "text": "The fixed test set has no gels yet, so the new model cannot be verified to be better."}
        small = new["n"] < MIN_GOLD
        if old is None:
            return {"ok": not small, "level": "warn" if small else "ok",
                    "text": "No active model to compare with."}
        better = new["accuracy"] >= old["accuracy"]
        safer = new["missed_positive"] <= old["missed_positive"]
        if better and safer:
            text = (f"Recommended to approve: accuracy {new['accuracy']:.0%} vs {old['accuracy']:.0%}, "
                    f"missed bands {new['missed_positive']} vs {old['missed_positive']}.")
            if small:
                text += f" Note: the test set is small ({new['n']} gels, at least {MIN_GOLD} recommended)."
            return {"ok": True, "level": "warn" if small else "ok", "text": text}
        why = []
        if not better:
            why.append(f"accuracy dropped ({new['accuracy']:.0%} vs {old['accuracy']:.0%})")
        if not safer:
            why.append(f"more missed monoclonal bands ({new['missed_positive']} vs {old['missed_positive']})")
        return {"ok": False, "level": "bad", "text": "Not recommended: " + ", ".join(why) + "."}

    # ------------------------------------------------------------ approval
    def approve(self, version, name, note=""):
        """Make `version` the active model (approval of a candidate, or rollback)."""
        with self.lock:
            info = self._version(version)
            if not info or info["status"] in ("rejected", "superseded"):
                raise ValueError("Version not available")
            gm = self._load(version)
            if gm is None:
                raise ValueError("Could not load the model file")
            for x in self.reg["versions"]:
                if x["status"] == "active":
                    x["status"] = "retired"
            info.update(status="active", approved_by=name, approved_at=now(), notes=note or info.get("notes", ""))
            self.reg["active"] = version
            self._save()
            self.model = gm
        return info

    def reject(self, version, name, reason=""):
        with self.lock:
            info = self._version(version)
            if not info or info["status"] != "candidate":
                raise ValueError("No such candidate model")
            info.update(status="rejected", approved_by=name, approved_at=now(), notes=reason)
            self._save()
        return info

    def set_threshold(self, n):
        with self.lock:
            self.reg["threshold"] = max(10, int(n))
            self._save()

    def summary(self):
        vs = [{k: v for k, v in x.items() if k != "lab_ids"} for x in self.reg["versions"]]
        return {"active": self.active, "threshold": self.reg["threshold"], "counts": self.counts(),
                "state": self.state, "versions": list(reversed(vs)),
                "candidate": next((x for x in vs if x["status"] == "candidate"), None),
                "min_gold": MIN_GOLD}
