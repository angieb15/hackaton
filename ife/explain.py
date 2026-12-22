"""Show what the model sees and what its answer depends on.


Two kinds of evidence, both taken from the networks that give the answer:
  * height scores - LaneNet scores every pattern at every height; the answer is
    the strongest row, so this is the decision itself, not an approximation;
  * removal map   - each small piece of the image is smoothed away in turn and
    the model re-run. The map shows how much of a pattern's score is lost, i.e.
    what the answer actually depends on. It works for any model.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
from . import geometry as geo
from .augment import GAPS, OUT_H, OUT_W, SEGMENTS, plain
from .labels import LANES, N_INTACT, PATTERNS
from .model import LaneNet
from .predict import Classifier

OFF_X, OFF_Y = (geo.CROP_W - OUT_W) // 2, (geo.CROP_H - OUT_H) // 2     # crop -> network input
# image columns tested one at a time: gap, ELP, gap, G, gap, A ... (gaps show reliance on the background)
COLUMNS = [(max(a - OFF_X, 0), min(b - OFF_X, OUT_W), name) for (a, b), name in sorted(
    [(s, n) for s, n in zip(SEGMENTS, LANES)] + [(g, "gap") for g in GAPS]) if min(b - OFF_X, OUT_W) - max(a - OFF_X, 0) > 1]
STEP = 8
WINDOW = {"gel": 24, "strip": 48}        # rows removed at a time: enough to cover a whole band (tuned on validation data)
SHOW_ABOVE = 0.15                        # patterns scored lower have no evidence worth mapping


@dataclass
class Evidence:
    image: np.ndarray      # OUT_H, OUT_W, 3 uint8: the network input
    prob: np.ndarray       # 8 scores
    rows: np.ndarray       # 8, R: score of each pattern at each height
    loss: dict             # pattern index -> (heights, columns): share of the score lost, 0..1
    without: dict          # pattern index -> same shape: score after removal
    centres: np.ndarray    # image row at the middle of each tested piece


def _remove(x, a, b, l, r):
    """Smooth away rows a:b of columns l:r: a straight blend between what is above and below."""
    out = x.clone()
    top = x[:, max(a - 3, 0):a, l:r].mean(1) if a > 0 else None
    bot = x[:, b:b + 3, l:r].mean(1) if b < x.shape[1] else None
    top, bot = (bot if top is None else top), (top if bot is None else bot)
    w = torch.linspace(0, 1, b - a, device=x.device)[None, :, None]
    out[:, a:b, l:r] = top[:, None] * (1 - w) + bot[:, None] * w
    return out


@torch.no_grad()
def _score(clf: Classifier, x, bs=64):
    return torch.cat([torch.stack([torch.sigmoid(n(x[i:i + bs])[0]) for n in clf.nets]).mean(0) for i in range(0, len(x), bs)]).cpu().numpy()


@torch.no_grad()
def _score_pieces(clf: Classifier, x, pieces, bs=128):
    """Scores after each removal. Same numbers as `_score` on the full images, but
    LaneNet lanes that a removal does not touch are computed only once."""
    batch = torch.stack([_remove(x, *p) for p in pieces]); total = 0
    for net in clf.nets:
        if not isinstance(net, LaneNet):
            total = total + _score(Classifier.of([net], clf.dev), batch); continue
        base = net.encoder(net.lanes(x[None])[0]).squeeze(-1)
        f = base[None].repeat(len(pieces), 1, 1, 1)
        hit = [(i, j) for i, (_, _, l, r) in enumerate(pieces) for j, s in enumerate(net.starts) if s < r and s + net.LANE_W > l]
        i, j = (torch.tensor(v, device=x.device) for v in zip(*hit))
        for a in range(0, len(hit), bs):
            ii, jj = i[a:a + bs], j[a:a + bs]
            f[ii, jj] = net.encoder(net.lanes(batch[ii])[torch.arange(len(ii), device=x.device), jj]).squeeze(-1)
        total = total + torch.sigmoid(net.compare(f)[0]).cpu().numpy()
    return total / len(clf.nets)


@torch.no_grad()
def explain(clf: Classifier, crop_u8: np.ndarray, kind="gel") -> Evidence:
    x = plain(torch.from_numpy(np.ascontiguousarray(crop_u8))[None].permute(0, 3, 1, 2).to(clf.dev))
    outs = [n(x) for n in clf.nets]
    prob = torch.stack([torch.sigmoid(a) for a, _ in outs]).mean(0)[0].cpu().numpy()
    rows = torch.stack([torch.sigmoid(r) for _, r in outs]).mean(0)[0].cpu().numpy()
    centres, h = np.arange(STEP // 2, OUT_H, STEP), WINDOW[kind] // 2
    loss, without, shown = {}, {}, np.flatnonzero(prob >= SHOW_ABOVE)
    if len(shown):
        pieces = [(max(c - h, 0), min(c + h, OUT_H), l, r) for c in centres for l, r, _ in COLUMNS]
        q = _score_pieces(clf, x[0], pieces).reshape(len(centres), len(COLUMNS), 8)
        for k in shown:
            without[k], loss[k] = q[..., k], np.clip((prob[k] - q[..., k]) / prob[k], 0, 1)
    return Evidence((x[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8), prob, rows, loss, without, centres)


def expected_lanes(k: int) -> list[str]:
    """Lanes that define pattern k (ELP repeats every band, so it is not decisive)."""
    return ([["G", "A", "M"][k // 2]] if k < N_INTACT else []) + [["K", "L"][k % 2]]


def lane_effects(ev: Evidence, k: int) -> list[dict]:
    """For each lane or gap: the removal that hurts pattern k most, strongest first."""
    best = {}
    for j, (_, _, name) in enumerate(COLUMNS):
        i = int(ev.loss[k][:, j].argmax()); d = dict(lane=name, row=int(ev.centres[i]), loss=float(ev.loss[k][i, j]), score=float(ev.without[k][i, j]))
        if name not in best or d["loss"] > best[name]["loss"]:
            best[name] = d
    return sorted(best.values(), key=lambda d: -d["loss"])


GREEK = {"K": "κ", "L": "λ"}


def lane_name(l):
    return GREEK.get(l, l)


def reasons(ev: Evidence, cut=.5, refused=False) -> list[str]:
    """Plain sentences: what the reported pattern means, then the measured effect of removing its bands."""
    out, on = [], [k for k in np.argsort(-ev.prob) if ev.prob[k] >= cut]
    if refused:
        return ["The layout is unlike every IFE sample the model has seen, so the scores below mean nothing reliable. "
                "Check that the picture shows one sample, with the lane letters at the top and albumin at the bottom."]
    if not on:
        k = int(ev.prob.argmax())
        out.append(f"No pattern reaches the cut-off. The closest is {PATTERNS[k]}, at {ev.prob[k]:.2f}.")
    for k in on:
        by, want = {d["lane"]: d for d in lane_effects(ev, k)}, expected_lanes(k)
        where = (f"a band at the same height in lanes {want[0]} and {lane_name(want[1])}" if k < N_INTACT
                 else f"a band in lane {lane_name(want[0])} with no partner in G, A or M")
        t = f"{PATTERNS[k]} ({ev.prob[k]:.2f}): {where}. "
        t += "The score changes to " + " and ".join(f"{by[l]['score']:.2f} without the band in {lane_name(l)}" for l in want) + "."
        if max(by[l]["loss"] for l in want) < .3:
            t += " No single piece decides this answer, so look at it closely."
        odd = [d for n, d in by.items() if n not in want and n != "ELP" and d["loss"] >= .5]
        if odd:
            t += " It also relies on " + " and ".join("the gaps between lanes" if d["lane"] == "gap" else f"lane {lane_name(d['lane'])}" for d in odd) + ", which is unusual."
        out.append(t)
    maybe = [k for k in np.argsort(-ev.prob) if SHOW_ABOVE <= ev.prob[k] < cut]
    if maybe:
        out.append("Considered but not reported: " + ", ".join(f"{PATTERNS[k]} ({ev.prob[k]:.2f})" for k in maybe) + ".")
    return out
