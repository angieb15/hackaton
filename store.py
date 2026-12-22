"""
Records store: one CSV row per scanned gel. Opens directly in Excel (UTF-8 BOM).
Every change rewrites the file atomically, so it never gets half-written.
"""
from __future__ import annotations

import csv
import os
import threading
from datetime import datetime

FIELDS = [
    "scan_id", "sheet_id", "sheet_position", "sample_id", "image_file", "original_file", "scanned_at",
    # readable results (the three answers side by side)
    "human_result", "computer_result", "final_result",
    # computer (saved at scan time, hidden from the user until they answer)
    "ai_label", "ai_call", "ai_category", "ai_confidence", "ai_source",
    "ai_rule_label", "ai_model_label", "ai_model_version", "ai_top3", "ai_reasons",
    # every antibody the model sees (e.g. "G-K;--L"), its 8 scores, why it is unsure, and the networks that agree
    "ai_antibodies", "ai_scores", "ai_unsure", "ai_votes", "sample_kind",
    "source",                                    # camera | upload | scanner (empty: before the camera was added)
    # human
    "operator", "human_detected", "human_label", "human_other_text", "human_at",
    "human_edited", "human_first_label",
    # details of the reading: antibodies (e.g. "M-K;G-L"), IgD/IgE suspicion,
    # why "Unclear" (edge = borderline / bad = sample or photo not usable) and what is wrong
    "human_antibodies", "human_rare", "human_reason", "human_issue",
    "ai_band",
    "human_seconds",
    # comparison + verdict
    "auto_match", "verdict", "final_label", "final_antibodies", "notes", "reviewed_at", "status",
]

# label -> display text
LABEL_TEXT = {
    "negative": "Negative",
    "G-K": "IgG κ", "G-L": "IgG λ", "A-K": "IgA κ", "A-L": "IgA λ",
    "M-K": "IgM κ", "M-L": "IgM λ",
    "free-K": "κ only", "free-L": "λ only",
    "G-none": "IgG, no light chain seen", "A-none": "IgA, no light chain seen",
    "M-none": "IgM, no light chain seen",
    "biclonal": "More than one antibody", "review": "Borderline finding", "other": "Other",
    "retake": "Photo retake needed",
}


HEAVY = {"G": "IgG", "A": "IgA", "M": "IgM"}
LIGHT = {"K": "κ", "L": "λ"}


# antibodies: (heavy, light) with "-" for a chain that is not seen; in the file "G-K;--L"
def ab_text(h, l):
    if h == "-":
        return f"{LIGHT[l]} only"
    if l == "-":
        return f"{HEAVY[h]}, no light chain"
    return f"{HEAVY[h]} {LIGHT[l]}"


def canonical(antibodies):
    """One fixed order (IgG, IgA, IgM, light chain only), so that lists can be compared."""
    return sorted({tuple(a) for a in antibodies}, key=lambda a: ("GAM-".index(a[0]), "KL-".index(a[1])))


def join_abs(antibodies):
    return ";".join(f"{h}-{l}" for h, l in antibodies)


def split_abs(text):
    """"G-K;--L" -> [("G", "K"), ("-", "L")]"""
    return [(x[0], x[2]) for x in (text or "").split(";") if len(x) == 3]


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class Store:
    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.rows = []
        if os.path.exists(path):
            with open(path, encoding="utf-8-sig", newline="") as f:
                self.rows = [{k: r.get(k, "") for k in FIELDS} for r in csv.DictReader(f)]
            for r in self.rows:                      # files from older versions
                if not r["computer_result"] and r["ai_label"]:
                    r["computer_result"] = LABEL_TEXT.get(r["ai_label"], r["ai_label"])
                if not r["human_result"] and r["human_label"]:
                    r["human_result"] = LABEL_TEXT.get(r["human_label"], r["human_label"])
                if not r["final_result"] and r["final_label"]:
                    r["final_result"] = LABEL_TEXT.get(r["final_label"], r["final_label"])

    def _flush(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            w.writerows(self.rows)
        os.replace(tmp, self.path)

    def next_id(self, taken=None):
        """S<date>-0001, S<date>-0002 ... never one already used (in the records, or
        by `taken(id)` - e.g. a picture left on disk)."""
        day = datetime.now().strftime('%Y%m%d')
        used = {r["scan_id"] for r in self.rows}
        n = sum(sid.startswith(f"S{day}-") for sid in used) + 1
        while f"S{day}-{n:04d}" in used or (taken and taken(f"S{day}-{n:04d}")):
            n += 1
        return f"S{day}-{n:04d}"

    def add(self, row):
        with self.lock:
            full = {k: "" for k in FIELDS}
            full.update({k: str(v) for k, v in row.items()})
            self.rows.append(full)
            self._flush()
            return full

    def update(self, scan_id, **kw):
        with self.lock:
            for r in self.rows:
                if r["scan_id"] == scan_id:
                    r.update({k: str(v) for k, v in kw.items()})
                    self._flush()
                    return r
        return None

    def remove(self, scan_ids):
        ids = set(scan_ids)
        with self.lock:
            self.rows = [r for r in self.rows if r["scan_id"] not in ids]
            self._flush()

    def get(self, scan_id):
        return next((r for r in self.rows if r["scan_id"] == scan_id), None)

    def all(self):
        return list(self.rows)
