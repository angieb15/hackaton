"""
The gel model as the station uses it: sample pictures in -> readings, marks and evidence out.

The networks live in ife/ (LaneNet: five small networks that compare the six lanes row by row,
and a locator that finds the printed marks of a 9 IF sheet). Weights: models/ife/.
How they were built and tested: training/lanenet/README.md.

A sample is read as 8 separate yes/no questions (IgG/IgA/IgM with κ or λ, free κ, free λ), so
several antibodies in one sample are all named. Confidence: 0 = a coin flip on at least one of the
questions, 1 = certain. Below 0.5 the station answers "Unclear" and the reader decides. In scores: a band
is reported from 0.70 ("positive_from" in models/ife/config.json) and denied only up to 0.25.
"""
from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch

from ife import explain as ex
from ife import gels, geometry as geo
from ife import strips
from ife.input_check import InputCheck, thumbnail
from ife.labels import N_INTACT, PATTERNS
from ife.locator import Locator
from ife.model import build
from ife.paths import LOCK, WEIGHTS
from ife.predict import POSITIVE_FROM, Classifier, confidence, device, sureness
from store import LABEL_TEXT, ab_text, canonical, join_abs

SHIPPED = "lanenet-1"                    # name of the model that comes with the app
HEADER = 24                              # white strip with the lane letters, above each sample of a 9 IF sheet
TILE_W, TILE_H = geo.CELL_W, geo.CELL_H + HEADER
MARK = (109, 105, 255)                   # BGR, coral of the logo: the model's marks (--mark in static/app.css)
CUT = 0.5                                # the side a score is on; whether it is sure enough to answer: ife.predict.sureness
CFG = json.loads((WEIGHTS / "config.json").read_text())
N_BASE = sum(CFG["oof"][k]["n"] for k in ("gels", "strips"))          # samples the shipped model learned from

ANTIBODIES = [(h, l) for h in "GAM" for l in "KL"] + [("-", "K"), ("-", "L")]      # same order as PATTERNS
NAMES = [ab_text(h, l) for h, l in ANTIBODIES]                                     # "IgG κ" ... "λ only"
KEYS = [f"free-{l}" if h == "-" else f"{h}-{l}" for h, l in ANTIBODIES]            # the station's labels


def label_of(antibodies) -> str:
    """List of (heavy, light) -> the station's single label."""
    if not antibodies:
        return "negative"
    return KEYS[ANTIBODIES.index(tuple(antibodies[0]))] if len(antibodies) == 1 else "biclonal"


# --------------------------------------------------------------------------- #
# parts shared by every model version
# --------------------------------------------------------------------------- #
_shared: dict = {}


def _part(name, make):
    with LOCK:
        if name not in _shared:
            _shared[name] = make()
        return _shared[name]


def _device():
    return _part("device", device)


def _marks_at(im):
    """(homography, quality) from the sheet's 16 printed marks, or None. Only the form the network learned has them."""
    loc = _part("locator", lambda: Locator(dev=_device()))
    with LOCK:
        H, q = loc(im)
    if H is None or q["marks"] < CFG["min_marks"]:
        return None
    q["reliable"] = q["residual_px"] <= CFG["max_residual_px"] * im.shape[1] / 1800
    return H, q


def _agree(H, marks_H, tolerance=.35):
    """Do both ways of locating put every sample in the same place (within a third of a lane)?"""
    at = lambda h, s: cv2.perspectiveTransform(geo.cell_quad(s)[None], geo.of_sample(h, s))[0]
    a, b = (np.stack([at(h, s) for s in range(1, 10)]) for h in (H, marks_H))
    lane = np.linalg.norm(b[:, 1] - b[:, 0], axis=1).mean() * .161
    return float(np.linalg.norm(a.mean(1) - b.mean(1), axis=1).max()) < tolerance * lane


def find_gel(img_bgr):
    """(sheet turned upright, homographies, quality) if the photo shows a 9 IF sheet in any orientation, else None.
    If the photo shows much more than the sheet (a camera above a table), only the part with the sheet is returned.

    The gels themselves say where each sample is, so any picture size, spacing or printed form will do.
    Where the printed marks are readable too they must agree, otherwise the sheet is marked unreliable;
    they also find sheets on which the gels are not enough (many empty places)."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    views = [(rgb, rgb)] + [(rgb[y0:y1, x0:x1], look) for (x0, y0, x1, y1), look in gels.close_ups(rgb)]
    sure = lambda f: f[3] > 0 and f[2] >= gels.SURE
    best = None                                             # the photo as it is, then the sheet inside it; upright, then turned
    for turns in ((0,), (2, 1, 3)):
        for part, look in views:
            if best and sure(best[1]):
                break
            found = gels.find_gels(look, turns)
            if found and (best is None or (found[3] > 0, found[2]) > (best[1][3] > 0, best[1][2])):
                best = part, found
    if best:
        part, (turns, H, score, seen) = best
        im = np.ascontiguousarray(np.rot90(part, turns))
        marks = _marks_at(im)
        if marks and not seen:
            H, q = marks
        else:
            q = dict(score=score, seen=seen, reliable=seen > 0 and (not marks or _agree(H, marks[0])))
        return cv2.cvtColor(im, cv2.COLOR_RGB2BGR), H, q
    for part, _ in views:
        for turns in (0, 2, 1, 3):
            im = np.ascontiguousarray(np.rot90(part, turns))
            marks = _marks_at(im)
            if marks:
                return cv2.cvtColor(im, cv2.COLOR_RGB2BGR), *marks
    return None


def crop_gel(img_bgr, H, sample):
    """What the networks receive: one sample of a 9 IF sheet, straightened (RGB)."""
    return geo.rectify(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), H, sample)


def crop_single(img_bgr):
    """The same for a picture of one sample (lane letters at the top, albumin at the bottom)."""
    return strips.to_canonical(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))


def looks_like_sample(crop) -> bool:
    return bool(_part("check", InputCheck)([crop])[0])


def fit_box(img_bgr, box, shift=0.12, step=0.03):
    """Nudge a box found by its gaps to where a sample normally sits in its picture: the networks and the
    input check expect the letters and the gel at a fixed height, and a cut by gaps leaves uneven white edges.
    Moves one edge at a time, by at most `shift` of the box, and only while the picture fits better."""
    check, (H, W) = _part("check", InputCheck), img_bgr.shape[:2]
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    place = lambda m: (max(0, round(x0 + m[0] * w)), max(0, round(y0 + m[1] * h)), min(W, round(x1 + m[2] * w)), min(H, round(y1 + m[3] * h)))

    def score(moves):
        bs = [place(m) for m in moves]
        return check.score(np.stack([thumbnail(crop_single(img_bgr[b[1]:b[3], b[0]:b[2]])) for b in bs]))
    if w < 16 or h < 16:
        return box
    best, now = (0.0,) * 4, float(score([(0.0,) * 4])[0])
    for size in (2 * step, step, step / 2):
        for _ in range(8):
            tries = [tuple(best[j] + d * (j == e) for j in range(4)) for e in range(4) for d in (-size, size)]
            tries += [tuple(best[j] + d * (j in (1, 3)) for j in range(4)) for d in (-size, size)]
            tries = [t for t in tries if max(map(abs, t)) <= shift + 1e-9]
            s = score(tries)
            if not s.min() < now - 1e-4:
                break
            best, now = tries[int(s.argmin())], float(s.min())
    return place(best)


# --------------------------------------------------------------------------- #
# from the networks' coordinates to the picture on screen
# --------------------------------------------------------------------------- #
def _to_picture(kind, cx, cy):
    """Position in the networks' picture -> fractions of the picture the reader sees."""
    if kind == "gel":
        return (cx / geo.X_SCALE - geo.MARGIN) / geo.CELL_W, (cy - geo.MARGIN + HEADER) / TILE_H
    return ((cx * strips._sx + strips._ox) + .5) / 128, (strips.ALB_ROW - (cy - strips.ALB_CROP) / strips.V_SCALE + .5) / 128


def _marks(kind, on, rows):
    """One box per lane that carries a reported band: [{x0, x1, y0, y1, name}].
    Two antibodies that claim the same band (IgM κ and IgM λ, say) share its box, with both names."""
    out, seen = [], []
    for k in on:
        h, l = ANTIBODIES[k]
        for j, lane in enumerate(([1 + "GAM".index(h)] if h != "-" else []) + [4 + "KL".index(l)]):
            same = next((o for ln, row, o in seen if ln == lane and abs(row - rows[k]) <= 3), None)
            if same:
                same["name"] = " / ".join(filter(None, [same["name"], NAMES[k] if j == 0 else ""]))
                continue
            cx = (geo.LANE_X[lane] * geo.CELL_W + geo.MARGIN) * geo.X_SCALE
            a, b = _to_picture(kind, cx - 15.5, rows[k] - 9), _to_picture(kind, cx + 15.5, rows[k] + 9)
            x, y = sorted((a[0], b[0])), sorted((a[1], b[1]))
            fr = [round(float(np.clip(v, 0, 1)), 4) for v in (*x, *y)]
            out.append(dict(x0=fr[0], x1=fr[1], y0=fr[2], y1=fr[3], name=NAMES[k] if j == 0 else ""))
            seen.append((lane, rows[k], out[-1]))
    return out


@dataclass
class Reading:
    label: str                           # station label; "review" = not sure enough, the reader decides
    antibodies: list                     # what the model sees, also when it is not sure enough
    confidence: float
    why_unsure: str = ""                 # "low confidence" | "unreliable gel alignment" | "not an IFE sample"
    scores: dict = field(default_factory=dict)
    top: dict = field(default_factory=dict)
    votes: int = 0                       # networks (of `networks`) that give this very answer
    networks: int = 0
    band: dict | None = None
    reasons: list = field(default_factory=list)

    @property
    def antibody_text(self):
        return join_abs(self.antibodies)


def _app_words(t: str) -> str:
    """IFE's names -> the station's: "IgG-κ" -> "IgG κ", "Free κ" -> "κ only"."""
    for p, n in zip(PATTERNS, NAMES):
        t = t.replace(p, n)
    return t


class GelModel:
    def __init__(self, nets, refer_below=CFG["refer_below"]):
        self.clf, self.refer_below = Classifier.of(nets, _device()), refer_below

    @classmethod
    def load(cls, path=None) -> "GelModel | None":
        """The model shipped with the app, or (path) a version trained in this lab."""
        try:
            if path is None:
                files = sorted(WEIGHTS.glob("member*.pt"))
                states = [torch.load(f, map_location="cpu", weights_only=True)["state"] for f in files]
            else:
                states = torch.load(path, map_location="cpu", weights_only=True)["members"]
            if not states:
                raise FileNotFoundError(f"no networks in {WEIGHTS}")
            nets = []
            for s in states:
                n = build("lanenet"); n.load_state_dict(s); nets.append(n.to(_device()).eval())
            return cls(nets)
        except Exception as e:
            print(f"[model] could not load {path or WEIGHTS}: {e}")
            return None

    def states(self):
        with LOCK:
            return [{k: v.detach().cpu().clone() for k, v in n.state_dict().items()} for n in self.clf.nets]

    # ---------------------------------------------------------------- reading
    def scores(self, crops):
        """(networks, samples, 8) scores and (samples, 8) band rows."""
        with LOCK:
            return self.clf(np.stack(crops))

    def read(self, crops, kind="gel", reliable=True) -> list[Reading]:
        P, rows = self.scores(crops)
        conf, mean = confidence(P), P.mean(0)
        known = [True] * len(crops) if kind == "gel" else [looks_like_sample(c) for c in crops]
        return [self._reading(P[:, i], mean[i], rows[i], float(conf[i]), kind, reliable, known[i]) for i in range(len(crops))]

    def _reading(self, members, p, rows, conf, kind, reliable, known) -> Reading:
        if not known:            # the networks would call an unrelated picture "Negative" with confidence
            return Reading("review", [], 0.0, "not an IFE sample", reasons=[
                "The picture does not look like an IFE sample, so the computer gives no answer. "
                "Check that it shows six lanes, with the lane letters at the top and albumin at the bottom."])
        on = [k for k in np.argsort(-p, kind="stable") if p[k] >= CUT]
        abs_ = canonical([ANTIBODIES[k] for k in on])
        unsure = "unreliable gel alignment" if not reliable else "low confidence" if conf < self.refer_below else ""
        options = {KEYS[k]: float(p[k]) for k in range(8)} | {"negative": float(1 - p.max())}
        top = dict(sorted(options.items(), key=lambda t: -t[1])[:max(3, len(on))])
        votes = int(((members >= CUT) == (p >= CUT)).all(1).sum())
        r = Reading("review" if unsure else label_of(abs_), abs_, round(conf, 3), unsure,
                    {KEYS[k]: round(float(p[k]), 4) for k in range(8)}, {k: round(v, 3) for k, v in top.items()}, votes, len(members))
        marks = _marks(kind, on, rows)
        if marks:
            r.band = marks[0] | ({"more": marks[1:]} if len(marks) > 1 else {})
        r.reasons = self._reasons(r, p, on)
        return r

    @staticmethod
    def _reasons(r, p, on):
        out = []
        if r.why_unsure == "low confidence":
            k = int(sureness(p).argmin())
            out.append(f"Not sure enough to answer: {NAMES[k]} scores {p[k]:.2f}. "
                       f"A band is reported from {POSITIVE_FROM:.2f} and ruled out only up to {CUT * (1 - CFG['refer_below']):.2f}.")
        elif r.why_unsure:
            out.append("The printed marks of the sheet were not found precisely, so the lanes may be misplaced.")
        for k in on:
            h, l = ANTIBODIES[k]; light = {"K": "κ", "L": "λ"}[l]
            out.append(f"{NAMES[k]} ({p[k]:.2f}): " + (f"a band in {light} with no partner in G, A or M." if h == "-"
                       else f"a band at the same height in {h} and {light}."))
        if not on:
            k = int(p.argmax())
            out.append(f"No sharp band in G, A, M, κ or λ. The closest is {NAMES[k]}, at {p[k]:.2f}.")
        out.append(f"{r.votes} of {r.networks} networks give exactly this answer.")
        return out

    # ---------------------------------------------------------------- evidence
    def evidence(self, crop, kind="gel") -> dict:
        """What the model received, what it found at each height and what each score depends on."""
        with LOCK:
            ev = ex.explain(self.clf, crop, "gel" if kind == "gel" else "strip")
            members = self.clf(crop[None])[0][:, 0]
        refused = kind != "gel" and not looks_like_sample(crop)
        maps = {int(k): dict(loss=ev.loss[k].round(3).tolist(), without=ev.without[k].round(3).tolist()) for k in ev.loss}
        h, w = ev.image.shape[:2]
        ok, png = cv2.imencode(".png", cv2.cvtColor(ev.image, cv2.COLOR_RGB2BGR))
        return dict(
            image="data:image/png;base64," + base64.b64encode(png).decode(), w=w * 2, h=h, step=ex.STEP, cut=CUT,
            names=NAMES, keys=KEYS, scores=[round(float(v), 4) for v in ev.prob],
            low=[round(float(v), 4) for v in members.min(0)], high=[round(float(v), 4) for v in members.max(0)],
            networks=len(members), by_height=ev.rows.round(3).tolist(), maps=maps, centres=ev.centres.tolist(),
            cols=[(a * 2, b * 2, ex.lane_name(n)) for a, b, n in ex.COLUMNS],
            lanes=[dict(name=ex.lane_name(n), x=a + b) for a, b, n in ex.COLUMNS if n != "gap"],
            expected=[[ex.lane_name(x) for x in ex.expected_lanes(k)] for k in range(len(PATTERNS))],
            why=[_app_words(t) for t in ex.reasons(ev, CUT, refused=refused)], refused=refused)


def draw(img_bgr, band) -> np.ndarray:
    """The sample picture with the model's marks (for the enlarged view and the files on disk)."""
    out = img_bgr.copy()
    h, w = out.shape[:2]
    t = max(1, round(w / 300))
    for b in ([band] + band.get("more", [])) if band else []:
        p, q = (int(b["x0"] * w), int(b["y0"] * h)), (int(b["x1"] * w), int(b["y1"] * h))
        cv2.rectangle(out, p, q, MARK, t)
    return out


assert len(ANTIBODIES) == len(PATTERNS) and N_INTACT == 6 and all(k in LABEL_TEXT for k in KEYS)
