"""Label scheme: a sample is a *set* of monoclonal patterns.

The 66 answer strings in the data are combinations of 8 basic patterns, so the
task is multi-label over 8 outputs (not 66-way): rare or unseen combinations
remain predictable from well represented parts.
"""
from __future__ import annotations
import re
import numpy as np

PATTERNS = ["IgG-κ", "IgG-λ", "IgA-κ", "IgA-λ", "IgM-κ", "IgM-λ", "Free κ", "Free λ"]
INDEX = {p: i for i, p in enumerate(PATTERNS)}
N_PATTERNS = len(PATTERNS)
LANES = ["ELP", "G", "A", "M", "K", "L"]
N_INTACT = 6  # the first six patterns have a heavy chain


def parse_answer(answer: str) -> list[str]:
    """'Biclonal: IgG-κ + IgA-λ' -> ['IgG-κ', 'IgA-λ'] (order kept)."""
    if answer == "Negative":
        return []
    parts = re.sub(r"^(Biclonal|Triclonal): ", "", answer).split(" + ")
    for p in parts:
        if p not in INDEX:
            raise ValueError(f"unknown pattern {p!r} in {answer!r}")
    return parts


def encode(answer: str) -> np.ndarray:
    y = np.zeros(N_PATTERNS, np.float32)
    for p in parse_answer(answer):
        y[INDEX[p]] = 1
    return y


def decode(y) -> str:
    """Binary vector -> canonical answer string, matching the CSV wording."""
    on = [PATTERNS[i] for i in range(N_PATTERNS) if y[i]]
    if not on:
        return "Negative"
    n_intact = sum(p.startswith("Ig") for p in on)
    prefix = {2: "Biclonal: ", 3: "Triclonal: "}.get(n_intact, "Polyclonal bands: " if n_intact > 3 else "")
    return prefix + " + ".join(on)


def chain_flags(y) -> dict[str, int]:
    """8 patterns -> G/A/M/K/L presence, as in the CSV."""
    y = [bool(v) for v in y]
    return {"G": int(y[0] or y[1]), "A": int(y[2] or y[3]), "M": int(y[4] or y[5]),
            "K": int(y[0] or y[2] or y[4] or y[6]), "L": int(y[1] or y[3] or y[5] or y[7])}
