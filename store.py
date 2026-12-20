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
    "scan_id", "sample_id", "image_file", "original_file", "scanned_at",
    # computer (saved at scan time, hidden from the user until they answer)
    "ai_label", "ai_call", "ai_category", "ai_confidence", "ai_source",
    "ai_rule_label", "ai_model_label", "ai_model_version", "ai_top3", "ai_reasons",
    # human
    "operator", "human_detected", "human_label", "human_other_text", "human_at",
    "human_seconds",
    # comparison + verdict
    "auto_match", "verdict", "final_label", "notes", "reviewed_at", "status",
]

# label -> display text
LABEL_TEXT = {
    "negative": "No monoclonal protein",
    "G-K": "IgG κ", "G-L": "IgG λ", "A-K": "IgA κ", "A-L": "IgA λ",
    "M-K": "IgM κ", "M-L": "IgM λ",
    "free-K": "Free κ light chain", "free-L": "Free λ light chain",
    "biclonal": "Biclonal", "review": "Needs further review", "other": "Other",
    "retake": "Photo retake needed",
}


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

    def _flush(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            w.writerows(self.rows)
        os.replace(tmp, self.path)

    def next_id(self):
        return f"S{datetime.now().strftime('%Y%m%d')}-{len(self.rows) + 1:04d}"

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

    def get(self, scan_id):
        return next((r for r in self.rows if r["scan_id"] == scan_id), None)

    def all(self):
        return list(self.rows)
