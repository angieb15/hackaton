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
   a CANDIDATE model is trained automatically in the background on:
       base data (features of the original training set, e.g. the 4000 images)
     + our lab's verified gels (cases where human and computer disagreed get
       extra weight - they teach the most).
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
import joblib
import numpy as np
from model import DEFAULT_MODEL, FEATURE_VERSION, HEADER, TILE_H, TILE_W, GelModel, extract_features, fit, make_classifier

SAMPLE_SHAPE = (TILE_H + HEADER, TILE_W)     # a sample cut by sheet.split_if9 (with the letter strip)

TRAINABLE = {"negative", "G-K", "G-L", "A-K", "A-L", "M-K", "M-L", "free-K", "free-L"}
GOLD_EVERY = 5               # 1 in 5 verified gels -> gold test set (20%)
MIN_GOLD = 30                # below this the comparison is not statistically reliable
DISAGREE_WEIGHT = 3.0        # extra weight for cases the computer got wrong
DEFAULT_THRESHOLD = 200
BASE_TRIGGER = "Original model shipped with the app"
BASE_FEATURES = os.path.join(os.path.dirname(DEFAULT_MODEL), "base_features.npz")


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def is_gold(scan_id: str) -> bool:
    return int(hashlib.md5(scan_id.encode()).hexdigest(), 16) % GOLD_EVERY == 0


def verified(rows):
    """Records usable for learning: interpreted, final diagnosis set, known class."""
    # an inconclusive comparison is not a reliable answer - not used for training
    return [r for r in rows if r.get("status") == "done" and r.get("final_label") in TRAINABLE
            and r.get("verdict") != "inconclusive"]


def evaluate(gm: GelModel | None, X, y) -> dict | None:
    if gm is None or len(y) == 0:
        return None
    pred = gm.predict_X(X).astype(str)
    y = np.asarray(y).astype(str)
    pos = y != "negative"
    per_class = {}
    for c in sorted(set(y)):
        m = y == c
        per_class[c] = {"n": int(m.sum()), "recall": round(float((pred[m] == c).mean()), 3)}
    errors = [{"true": t, "pred": p} for t, p in zip(y, pred) if t != p]
    return {
        "n": int(len(y)),
        "accuracy": round(float((pred == y).mean()), 4),
        "missed_positive": int((pos & (pred == "negative")).sum()),   # most dangerous error
        "false_positive": int((~pos & ~np.isin(pred, ["negative", "review"])).sum()),
        "per_class": per_class,
        "errors": Counter(f"{e['true']}→{e['pred']}" for e in errors).most_common(8),
    }


class ModelManager:
    def __init__(self, data_dir: str, store):
        self.dir = os.path.join(data_dir, "models")
        os.makedirs(self.dir, exist_ok=True)
        self.reg_path = os.path.join(self.dir, "registry.json")
        self.cache_path = os.path.join(self.dir, "features_cache.joblib")
        self.images_dir = os.path.join(data_dir, "storage", "images")
        self.store = store
        self.lock = threading.Lock()
        self.state = {"running": False, "stage": "", "progress": 0.0, "error": "", "trigger": ""}
        self.reg = self._load_registry()
        self.model = self._load(self.reg["active"])

    # ------------------------------------------------------------ registry
    def _load_registry(self):
        if os.path.exists(self.reg_path):
            with open(self.reg_path, encoding="utf-8") as f:
                reg = json.load(f)
            for v in reg["versions"]:            # registries created by the Hebrew version
                if v["version"] == "base" and v.get("trigger", "").startswith("המודל"):
                    v["trigger"] = BASE_TRIGGER
            return reg
        base = {"version": "base", "file": None, "status": "active", "created_at": now(),
                "n_base": self._base_size(), "n_lab": 0, "lab_ids": [],
                "trigger": BASE_TRIGGER, "approved_by": "", "approved_at": "",
                "metrics": None, "notes": ""}
        reg = {"active": "base", "threshold": DEFAULT_THRESHOLD, "versions": [base]}
        self._save(reg)
        return reg

    def _save(self, reg=None):
        tmp = self.reg_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(reg or self.reg, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.reg_path)

    def _base_size(self):
        if os.path.exists(BASE_FEATURES):
            return int(len(np.load(BASE_FEATURES, allow_pickle=False)["y"]))
        return 0

    def _version(self, v):
        return next((x for x in self.reg["versions"] if x["version"] == v), None)

    def _load(self, v):
        info = self._version(v)
        path = DEFAULT_MODEL if (not info or not info["file"]) else os.path.join(self.dir, info["file"])
        gm = GelModel.load(path)
        if gm is None and path != DEFAULT_MODEL:          # a version made for older features
            print(f"[model] version {v} does not fit this program - using the model shipped with the app")
            gm = GelModel.load(DEFAULT_MODEL)
        return gm

    @property
    def active(self):
        return self.reg["active"]

    # ------------------------------------------------------------ data
    def _features(self, rows, progress_from, progress_to):
        cache = joblib.load(self.cache_path) if os.path.exists(self.cache_path) else {}
        if cache.get("__features__") != FEATURE_VERSION:      # features changed -> measure again
            cache = {"__features__": FEATURE_VERSION}
        X, keep = [], []
        for i, r in enumerate(rows):
            sid = r["scan_id"]
            if sid not in cache:
                img = cv2.imread(os.path.join(self.images_dir, r["image_file"]))
                if img is None or img.shape[:2] != SAMPLE_SHAPE:   # only samples cut from 9 IF sheets
                    continue
                cache[sid] = extract_features(img)
            X.append(cache[sid])
            keep.append(r)
            if i % 10 == 0:
                self.state["progress"] = progress_from + (progress_to - progress_from) * (i + 1) / max(len(rows), 1)
        joblib.dump(cache, self.cache_path)
        return (np.stack(X) if X else np.zeros((0, 1))), keep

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

            self.state["stage"] = "Extracting features from lab gels"
            Xl, train_rows = self._features(train_rows, 0.0, 0.5)
            Xg, gold_rows = self._features(gold_rows, 0.5, 0.65)
            yl = np.array([r["final_label"] for r in train_rows])
            yg = np.array([r["final_label"] for r in gold_rows])
            wl = np.array([DISAGREE_WEIGHT if r.get("auto_match") == "no" else 1.0 for r in train_rows])

            parts_X, parts_y, parts_w = [], [], []
            n_base = 0
            if os.path.exists(BASE_FEATURES):
                b = np.load(BASE_FEATURES, allow_pickle=False)
                parts_X.append(b["X"].astype(np.float32)); parts_y.append(b["y"].astype(str)); parts_w.append(np.ones(len(b["y"])))
                n_base = len(b["y"])
            if len(yl):
                parts_X.append(Xl); parts_y.append(yl); parts_w.append(wl)
            if not parts_X:
                raise RuntimeError("No training data")
            X, y, w = np.concatenate(parts_X), np.concatenate(parts_y), np.concatenate(parts_w)
            if len(set(y)) < 2:
                raise RuntimeError("At least two diagnosis types are needed to train")

            self.state.update(stage="Training new model", progress=0.7)
            clf = fit(make_classifier(), X, y, sample_weight=w)
            cand = GelModel(clf, sorted(set(map(str, y))))

            self.state.update(stage="Comparing with the active model on the fixed test set", progress=0.9)
            m_new, m_old = evaluate(cand, Xg, yg), evaluate(self.model, Xg, yg)

            with self.lock:
                for x in self.reg["versions"]:
                    if x["status"] == "candidate":
                        x["status"] = "superseded"
                num = 1 + sum(x["version"] != "base" for x in self.reg["versions"])
                ver = f"v{num}"
                fn = f"{ver}.joblib"
                cand.save(os.path.join(self.dir, fn))
                self.reg["versions"].append({
                    "version": ver, "file": fn, "status": "candidate", "created_at": now(),
                    "n_base": n_base, "n_lab": int(len(yl)), "lab_ids": [r["scan_id"] for r in train_rows],
                    "n_disagreements": int((wl > 1).sum()), "lab_classes": dict(Counter(yl.tolist())),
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
                "min_gold": MIN_GOLD, "base_features": os.path.exists(BASE_FEATURES)}
