"""
Second Look - interpretation station (local web app).

    python app.py                 -> opens http://localhost:8000 in the browser

How a scan flows
----------------
1. The scanner/camera saves an image into  inbox/   (or the user uploads it).
2. In the background the computer analyses it immediately and saves its
   answer in storage/records.csv  - the answer is NOT sent to the browser.
3. The browser shows the image (zoom / pan / contrast). The lab worker answers:
   "Positive" (+ chooses heavy/light chain), "Negative" or "Unclear".
4. Only then the server reveals the computer's answer: split screen,
   left = human, right = computer, automatic match check.
5. The worker confirms whether the computer's identification is correct and
   the final label. Everything is saved in the CSV (export from the UI).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser

import cv2
from flask import Flask, abort, jsonify, request, send_file, send_from_directory

from gel_analyzer import analyze, draw
from sheet import LAYOUTS, draw_split, split_sheet
from retrain import ModelManager
from store import LABEL_TEXT, Store, now

# RES  = read-only program files (static/, models/) - inside the .app when packaged
# DATA = where scans and records are kept - the user's Documents when packaged
SRC = os.path.dirname(os.path.abspath(__file__))
RES = getattr(sys, "_MEIPASS", SRC)


def _data_home():
    if os.environ.get("SECOND_LOOK_HOME"):
        return os.environ["SECOND_LOOK_HOME"]
    if getattr(sys, "frozen", False):
        return os.path.join(os.path.expanduser("~"), "Documents", "Second Look")
    return SRC


DATA = _data_home()
INBOX = os.path.join(DATA, "inbox")
STORAGE = os.path.join(DATA, "storage")
IMAGES = os.path.join(STORAGE, "images")
ANNOT = os.path.join(STORAGE, "annotated")
ORIG = os.path.join(STORAGE, "originals")
SHEETS = os.path.join(STORAGE, "sheets")
for d in (INBOX, IMAGES, ANNOT, ORIG, SHEETS):
    os.makedirs(d, exist_ok=True)

IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
store = Store(os.path.join(STORAGE, "records.csv"))
models = ModelManager(DATA, store)      # active model + versions + retraining
# records from earlier versions: a disagreement still waiting must go to a second reader
for _r in store.all():
    if _r["status"] == "answered" and not _r["route"] and _r["auto_match"] == "no":
        store.update(_r["scan_id"], route="Disagreement with the model")
app = Flask(__name__, static_folder=os.path.join(RES, "static"), static_url_path="/static")

# the page polls /api/queue and /api/stats every few seconds - keep them out of the terminal
import logging  # noqa: E402


class _QuietPolling(logging.Filter):
    def filter(self, record):
        msg = record.getMessage()
        return not ("/api/queue" in msg or "/api/stats" in msg)


logging.getLogger("werkzeug").addFilter(_QuietPolling())


# --------------------------------------------------------------------------- #
# settings: what arrives from the scanner - a sheet of 9 samples or a single gel
# --------------------------------------------------------------------------- #
SETTINGS_FILE = os.path.join(DATA, "settings.json")
DEFAULT_SETTINGS = {"input_mode": "sheet", "layout": "3x3"}


def load_settings():
    s = dict(DEFAULT_SETTINGS)
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            s.update(json.load(f))
    except (OSError, ValueError):
        pass
    if s["layout"] not in LAYOUTS:
        s["layout"] = "3x3"
    return s


def save_settings(s):
    with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
        json.dump(s, f, indent=2)


def text(label):
    return LABEL_TEXT.get(label, label)


def computer_text(label):
    """The model's answer written like a reading: "Positive · IgG κ"."""
    if label in ("negative", "review", "retake", ""):
        return {"review": "Unclear · borderline finding"}.get(label, text(label))
    return "Positive · " + text(label)


def rule_label(res):
    if res.category == "negative":
        return "negative"
    if res.category == "monoclonal":
        return f"{res.heavy}-{res.light}"
    if res.heavy is None and res.light:
        return f"free-{res.light}"
    return "review"


# --------------------------------------------------------------------------- #
# ingestion: analyse immediately, save, keep the answer hidden
# --------------------------------------------------------------------------- #
def band_mark(res, label, w, h):
    """Where the model's band is, as fractions of the image: {x0, x1, y0, y1}.
    Taken from the narrow bands the analyzer found in the lanes of the answer."""
    if label in ("negative", "review") or "-" not in label:
        return None
    heavy, light = label.split("-")
    lanes = [ln for ln in (heavy, light) if ln in res.lanes]
    bands = [b for ln in lanes for b in res.lanes[ln].bands if b.narrow]
    if not bands:
        bands = [b for ln in lanes for b in res.lanes[ln].bands]
    if not bands:
        return None
    lb = res.lanes[light] if light in res.lanes else None
    lb_bands = [b for b in bands if lb and b in lb.bands] or bands
    b = max(lb_bands, key=lambda x: x.height)
    half = max(b.width_px / 2, 0.02 * h)
    x0 = res.lanes["G"].x0 if "G" in res.lanes else res.gel_box[0]
    return {"x0": round(x0 / w, 4), "x1": round(res.gel_box[2] / w, 4),
            "y0": round((b.pixel_y - half) / h, 4), "y1": round((b.pixel_y + half) / h, 4)}


def ingest(path: str, sample_id: str = "", img=None, sheet_id: str = "",
           position: int | str = "") -> dict:
    """One gel image -> one row. For a sheet, ingest_sheet() passes the cut-out
    image and its place on the sheet."""
    if img is None:
        img = cv2.imread(path)
    if img is None:
        raise ValueError("cannot read image")
    scan_id = store.next_id()
    if sheet_id:
        orig = sheet_id + ".png"                       # original = the whole sheet
    else:
        ext = os.path.splitext(path)[1].lower()
        shutil.copy2(path, os.path.join(ORIG, scan_id + ext))
        orig = os.path.basename(path)
    cv2.imwrite(os.path.join(IMAGES, scan_id + ".png"), img)      # browser-friendly copy

    res = analyze(img)
    cv2.imwrite(os.path.join(ANNOT, scan_id + ".png"), draw(img, res, caption=False))
    rl = rule_label(res)
    h_img, w_img = img.shape[:2]
    ai_label, conf, src, top3, ml, ver = rl, res.confidence, "rules", {}, "", "rules"
    gm = models.model
    if gm is not None:
        ml, mconf, top3 = gm.predict(img)
        ai_label, conf, src, ver = ml, mconf, "model", models.active
    row = dict(
        scan_id=scan_id, sheet_id=sheet_id, sheet_position=position,
        sample_id=sample_id or os.path.splitext(os.path.basename(path))[0],
        image_file=scan_id + ".png", original_file=orig, scanned_at=now(),
        computer_result=computer_text(ai_label),
        ai_label=ai_label, ai_call=text(ai_label), ai_category=res.category,
        ai_confidence=round(conf, 3), ai_source=src, ai_rule_label=rl, ai_model_label=ml,
        ai_top3=json.dumps(top3, ensure_ascii=False), ai_model_version=ver,
        ai_reasons=" | ".join(res.reasons), status="pending",
        ai_band=json.dumps(band_mark(res, ai_label, w_img, h_img)),
    )
    return store.add(row)


def next_sheet_id():
    day = time.strftime("%Y%m%d")
    taken = {r["sheet_id"] for r in store.all()} | {
        os.path.splitext(f)[0] for f in os.listdir(SHEETS)}
    n = 1
    while f"SET{day}-{n:03d}" in taken:
        n += 1
    return f"SET{day}-{n:03d}"


def _split_and_ingest(sheet_id, img, layout, name):
    rows, cols = LAYOUTS[layout]
    cells = split_sheet(img, rows, cols)
    with open(os.path.join(SHEETS, sheet_id + ".json"), "w", encoding="utf-8") as f:
        json.dump({"sheet_id": sheet_id, "layout": layout, "file": name,
                   "boxes": [c["box"] for c in cells], "at": now()}, f)
    return [ingest(name, f"{sheet_id}-{c['position']}", c["image"], sheet_id, c["position"])
            for c in cells]


def ingest_sheet(path: str, layout: str | None = None, sheet_id: str = "") -> list:
    """A test-set sheet (9 samples): keep the whole sheet, cut it into single
    gels and analyse each one separately."""
    img = cv2.imread(path)
    if img is None:
        raise ValueError("cannot read image")
    layout = layout or load_settings()["layout"]
    sheet_id = sheet_id or next_sheet_id()
    shutil.copy2(path, os.path.join(ORIG, sheet_id + os.path.splitext(path)[1].lower()))
    cv2.imwrite(os.path.join(SHEETS, sheet_id + ".png"), img)
    return _split_and_ingest(sheet_id, img, layout, os.path.basename(path))


def ingest_any(path, sample_id="", mode=None):
    mode = mode or load_settings()["input_mode"]
    if mode == "sheet":
        return ingest_sheet(path)
    return [ingest(path, sample_id)]


def watch_inbox():
    """Scanner drop folder. Waits until a file stops growing, then ingests it."""
    sizes = {}
    while True:
        try:
            for fn in sorted(os.listdir(INBOX)):
                p = os.path.join(INBOX, fn)
                if os.path.splitext(fn)[1].lower() not in IMG_EXT or not os.path.isfile(p):
                    continue
                s = os.path.getsize(p)
                if sizes.get(p) == s and s > 0:
                    try:
                        ingest_any(p)
                        os.remove(p)
                    except Exception as e:                     # keep the file, report
                        print(f"[inbox] failed {fn}: {e}")
                        os.rename(p, p + ".failed")
                    sizes.pop(p, None)
                else:
                    sizes[p] = s
        except Exception as e:
            print("[inbox]", e)
        time.sleep(1.0)


# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #
BLIND = ("pending", "second", "expert")      # someone still has to read without hints


def public(r: dict) -> dict:
    """What the browser may see - blinding is enforced on the server, not only in the UI.
    * before the first reading: nothing but the image
    * while a second reader / expert is due: the earlier readings and the model stay hidden
    * a scan sent for repeat test: the model answer is never shown"""
    st = r.get("status", "")
    out = {k: r.get(k, "") for k in ("scan_id", "sheet_id", "sheet_position", "sample_id",
                                      "image_file", "original_file", "scanned_at", "status")}
    if st in BLIND:
        return out
    out.update({k: r.get(k, "") for k in (
        "operator", "human_detected", "human_label", "human_at", "human_result", "human_edited",
        "human_first_label", "human_rare", "human_reason", "human_issue", "notes", "route",
        "auto_match", "verdict", "final_label", "final_result", "reviewed_at",
        "second_operator", "second_label", "second_result", "second_at",
        "expert_operator", "expert_label", "expert_result", "expert_at")})
    out["antibodies"] = [x.split("-") for x in r.get("human_antibodies", "").split(";") if x]
    out["human_first_text"] = text(r.get("human_first_label", ""))
    out["final_text"] = r.get("final_result") or text(r.get("final_label", ""))
    if st in ("answered", "done"):
        out["computer_result"] = r.get("computer_result", "")
        out.update({k: r[k] for k in r if k.startswith("ai_")})
        out["ai_top3"] = json.loads(r["ai_top3"] or "{}")
        out["ai_band"] = json.loads(r["ai_band"] or "null")
        out["ai_reasons"] = [x for x in r["ai_reasons"].split(" | ") if x]
        out["annotated"] = f"/annotated/{r['scan_id']}.png"
    return out


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/images/<path:fn>")
def image(fn):
    return send_from_directory(IMAGES, fn)


@app.get("/annotated/<path:fn>")
def annotated(fn):
    r = store.get(os.path.splitext(fn)[0])
    if not r or r["status"] not in ("answered", "done"):
        abort(403)                                     # no peeking before answering
    return send_from_directory(ANNOT, fn)


@app.get("/api/labels")
def labels():
    return jsonify(LABEL_TEXT)


@app.get("/api/queue")
def queue():
    rows = store.all()
    me = (request.args.get("me") or "").strip().lower()
    pending = []
    for r in sorted((r for r in rows if r["status"] in BLIND),          # first readings first
                    key=lambda r: BLIND.index(r["status"])):
        p = public(r)
        # a second reading must be done by someone else - say so, without showing the answer
        p["mine"] = bool(me) and r["status"] != "pending" and me in (
            r["operator"].strip().lower(), r["second_operator"].strip().lower())
        pending.append(p)
    return jsonify(pending=pending, total=len(rows), model=bool(models.model),
                   model_version=models.active,
                   candidate_waiting=bool(models.pending_candidate()))


@app.get("/api/scan/<scan_id>")
def get_scan(scan_id):
    r = store.get(scan_id)
    return jsonify(public(r)) if r else abort(404)


@app.post("/api/upload")
def upload():
    files = request.files.getlist("file")
    if not files:
        abort(400)
    mode = request.form.get("mode") or load_settings()["input_mode"]
    out = []
    for f in files:
        ext = os.path.splitext(f.filename)[1].lower()
        if ext not in IMG_EXT:
            continue
        tmpdir = os.path.join(STORAGE, "_upload")
        os.makedirs(tmpdir, exist_ok=True)
        tmp = os.path.join(tmpdir, os.path.basename(f.filename))
        f.save(tmp)
        try:
            out += [public(r) for r in ingest_any(tmp, request.form.get("sample_id", ""), mode)]
        except ValueError as e:
            return jsonify(error=f"{f.filename}: {e}"), 400
        finally:
            os.remove(tmp)
    return jsonify(out)


@app.route("/api/settings", methods=["GET", "POST"])
def settings():
    s = load_settings()
    if request.method == "POST":
        d = request.get_json(force=True)
        if d.get("input_mode") in ("sheet", "single"):
            s["input_mode"] = d["input_mode"]
        if d.get("layout") in LAYOUTS:
            s["layout"] = d["layout"]
        save_settings(s)
    return jsonify(**s, layouts=list(LAYOUTS))


# --------------------------------------------------------------------------- #
# sheets (test sets of 9 samples)
# --------------------------------------------------------------------------- #
def _sheet_meta(sheet_id):
    try:
        with open(os.path.join(SHEETS, sheet_id + ".json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _sheet_rows(sheet_id):
    return sorted((r for r in store.all() if r["sheet_id"] == sheet_id),
                  key=lambda r: int(r["sheet_position"] or 0))


@app.get("/api/sheet/<sheet_id>")
def sheet_info(sheet_id):
    meta = _sheet_meta(sheet_id)
    if not meta:
        abort(404)
    rows = _sheet_rows(sheet_id)
    return jsonify(**meta, samples=[{
        "scan_id": r["scan_id"], "position": int(r["sheet_position"] or 0),
        "status": r["status"],
        "result": r["final_result"] if r["status"] in ("done", "retake") else ""} for r in rows],
        can_resplit=all(r["status"] == "pending" for r in rows))


@app.get("/sheets/<sheet_id>.png")
def sheet_image(sheet_id):
    return send_from_directory(SHEETS, sheet_id + ".png")


@app.get("/sheets/<sheet_id>/preview.png")
def sheet_preview(sheet_id):
    """The whole sheet with the cut lines and sample numbers."""
    meta = _sheet_meta(sheet_id)
    img = cv2.imread(os.path.join(SHEETS, sheet_id + ".png"))
    if meta is None or img is None:
        abort(404)
    cells = [{"position": i + 1, "box": b} for i, b in enumerate(meta["boxes"])]
    hl = request.args.get("hl", type=int)
    out = os.path.join(SHEETS, f"_{sheet_id}_preview.png")
    cv2.imwrite(out, draw_split(img, cells, highlight=hl))
    resp = send_file(out, mimetype="image/png")
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.post("/api/sheet/<sheet_id>/resplit")
def sheet_resplit(sheet_id):
    """Cut the sheet again with another layout - only while nothing on it was read."""
    d = request.get_json(force=True)
    layout = d.get("layout")
    meta = _sheet_meta(sheet_id)
    if not meta or layout not in LAYOUTS:
        abort(400)
    rows = _sheet_rows(sheet_id)
    if any(r["status"] != "pending" for r in rows):
        return jsonify(error="Samples on this sheet were already read - re-split is locked."), 409
    img = cv2.imread(os.path.join(SHEETS, sheet_id + ".png"))
    store.remove([r["scan_id"] for r in rows])
    for r in rows:
        for folder in (IMAGES, ANNOT):
            try:
                os.remove(os.path.join(folder, r["scan_id"] + ".png"))
            except OSError:
                pass
    new = _split_and_ingest(sheet_id, img, layout, meta.get("file", ""))
    return jsonify(ok=True, samples=[public(r) for r in new])


# --------------------------------------------------------------------------- #
# readings: first reader -> (approve | second reader) -> (expert)
# --------------------------------------------------------------------------- #
HEAVY = {"G": "IgG", "A": "IgA", "M": "IgM"}
LIGHT = {"K": "κ", "L": "λ"}
ISSUES = {"blurry": "Blurry or cropped photo", "smear": "Smear or dark background",
          "weak": "Sample too weak", "other": "Other (see note)"}


class BadAnswer(ValueError):
    pass


def parse_answer(d):
    """Validate one reading from the screen and turn it into a stored label.

    d = {v: neg|pos|unc|retake, antibodies: [{h: G|A|M|-, l: K|L|-}], rare: bool,
         why: edge|bad, issue: blurry|smear|weak|other, note}"""
    v = d.get("v")
    out = dict(v=v, antibodies=[], rare=bool(d.get("rare")) and v == "pos",
               why="", issue="", note=(d.get("note") or "").strip())
    if v == "neg":
        out["label"] = "negative"
    elif v == "unc" and d.get("why") == "edge":
        out.update(label="review", why="edge")
    elif v in ("unc", "retake"):
        issue = d.get("issue")
        if issue not in ISSUES:
            raise BadAnswer("Choose what is wrong with the sample or photo.")
        if issue == "other" and not out["note"]:
            raise BadAnswer("Describe the problem in the note.")
        out.update(v="retake", label="retake", why="bad", issue=issue)
    elif v == "pos":
        abs_ = []
        for a in d.get("antibodies") or []:
            h, l = a.get("h"), a.get("l")
            if h not in ("G", "A", "M", "-") or l not in ("K", "L", "-"):
                raise BadAnswer("Choose a heavy and a light chain.")
            if h == "-" and l == "-":
                raise BadAnswer("No chain visible? Choose Negative.")
            if (h, l) in abs_:
                raise BadAnswer("The same antibody was chosen twice.")
            abs_.append((h, l))
        if not 1 <= len(abs_) <= 4:
            raise BadAnswer("Choose between 1 and 4 antibodies.")
        out["antibodies"] = abs_
        if len(abs_) > 1:
            out["label"] = "biclonal"
        else:
            h, l = abs_[0]
            out["label"] = f"free-{l}" if h == "-" else f"{h}-none" if l == "-" else f"{h}-{l}"
    else:
        raise BadAnswer("Choose Negative, Positive or Unclear.")
    out["text"] = describe(out)
    return out


def ab_text(h, l):
    if h == "-":
        return f"{LIGHT[l]} only"
    if l == "-":
        return f"{HEAVY[h]}, no light chain"
    return f"{HEAVY[h]} {LIGHT[l]}"


def describe(a):
    """Readable result, e.g. "Positive · IgM λ + IgG κ · suspected IgD/IgE"."""
    if a["v"] == "neg":
        return "Negative"
    if a["label"] == "review":
        return "Unclear · borderline finding"
    if a["label"] == "retake":
        return "Photo retake needed · " + ISSUES[a["issue"]].lower()
    t = "Positive · " + " + ".join(ab_text(h, l) for h, l in a["antibodies"])
    return t + (" · suspected IgD/IgE" if a["rare"] else "")


def route_reasons(r, label, rare, edited):
    """Why a second reader is needed. Empty list = first reader may approve."""
    why = []
    if label == "review":
        why.append("Borderline finding")
    if label == "biclonal":
        why.append("More than one antibody (the model gives a single type)")
    if rare:
        why.append("Suspected IgD/IgE")
    if label != r["ai_label"] and label not in ("review", "biclonal"):
        why.append("Disagreement with the model")
    if edited:
        why.append("Reading corrected after seeing the model")
    return why


def _verdict(final, ai):
    return "" if final in ("retake", "review") else ("correct" if final == ai else "incorrect")


def _need_name(d):
    name = (d.get("operator") or "").strip()
    if not name:
        raise BadAnswer("Enter the reader's name first.")
    return name


@app.errorhandler(BadAnswer)
def _bad(e):
    return jsonify(error=str(e)), 400


@app.post("/api/scan/<scan_id>/human")
def human(scan_id):
    """First reading (blind)."""
    r = store.get(scan_id)
    if not r:
        abort(404)
    if r["status"] != "pending":
        return jsonify(public(r))                       # answer is final once given
    d = request.get_json(force=True)
    name = _need_name(d)
    a = parse_answer(d)
    common = dict(operator=name, human_detected={"neg": "no", "pos": "yes", "unc": "unclear",
                                                 "retake": "retake"}[a["v"]],
                  human_label=a["label"], human_result=a["text"], human_at=now(),
                  human_seconds=d.get("seconds", ""), human_rare="yes" if a["rare"] else "",
                  human_antibodies=";".join(f"{h}-{l}" for h, l in a["antibodies"]),
                  human_reason=a["why"], human_issue=a["issue"], notes=a["note"])
    if a["label"] == "retake":
        # not usable: repeat test. Not compared, model answer not shown, not used for training
        r = store.update(scan_id, **common, auto_match="", final_label="retake",
                         final_result=a["text"], reviewed_at=now(), status="retake")
        return jsonify(public(r))
    why = route_reasons(r, a["label"], a["rare"], False)
    r = store.update(scan_id, **common, auto_match="yes" if a["label"] == r["ai_label"] else "no",
                     route=" | ".join(why), status="answered")
    return jsonify(public(r))


@app.post("/api/scan/<scan_id>/edit-human")
def edit_human(scan_id):
    """Correct the first reading after the reveal. The first (blind) answer stays
    recorded, and a corrected reading always goes to a second reader."""
    r = store.get(scan_id)
    if not r or r["status"] not in ("answered", "done") or r["second_label"]:
        return jsonify(error="This reading can no longer be changed - a second reader already decided."), 409
    d = request.get_json(force=True)
    a = parse_answer(d)
    if a["label"] == "retake":
        raise BadAnswer("A photo problem can only be marked before the comparison.")
    first = r["human_first_label"] or r["human_label"]
    edited = a["label"] != first
    why = route_reasons(r, a["label"], a["rare"], edited)
    r = store.update(scan_id, human_detected={"neg": "no", "pos": "yes", "unc": "unclear"}[a["v"]],
                     human_label=a["label"], human_result=a["text"], human_first_label=first,
                     human_edited="yes" if edited else "", human_rare="yes" if a["rare"] else "",
                     human_antibodies=";".join(f"{h}-{l}" for h, l in a["antibodies"]),
                     human_reason=a["why"], human_issue="", notes=a["note"] or r["notes"],
                     auto_match="yes" if a["label"] == r["ai_label"] else "no",
                     route=" | ".join(why), status="answered",
                     final_label="", final_result="", verdict="", reviewed_at="")
    return jsonify(public(r))


@app.post("/api/scan/<scan_id>/approve")
def approve(scan_id):
    """First reader and model agree: the reading becomes the result."""
    r = store.get(scan_id)
    if not r or r["status"] != "answered":
        abort(400)
    if r["route"]:
        return jsonify(error="This scan needs a second reader: " + r["route"]), 409
    d = request.get_json(silent=True) or {}
    r = store.update(scan_id, final_label=r["human_label"], final_result=r["human_result"],
                     verdict=_verdict(r["human_label"], r["ai_label"]),
                     notes=d.get("notes", r["notes"]), reviewed_at=now(), status="done")
    models.maybe_autotrain()            # semi-automatic: trains a candidate, never activates it
    return jsonify(public(r))


@app.post("/api/scan/<scan_id>/to-second")
def to_second(scan_id):
    r = store.get(scan_id)
    if not r or r["status"] != "answered":
        abort(400)
    d = request.get_json(silent=True) or {}
    r = store.update(scan_id, route=r["route"] or "Sent by the first reader",
                     notes=d.get("notes", r["notes"]), status="second")
    return jsonify(public(r))


@app.post("/api/scan/<scan_id>/second")
def second(scan_id):
    """Second reader (or expert): a different person, blind to the earlier
    readings and to the model. Their answer is the result; a borderline second
    reading goes to an expert."""
    r = store.get(scan_id)
    if not r or r["status"] not in ("second", "expert"):
        abort(400)
    d = request.get_json(force=True)
    name = _need_name(d)
    earlier = {r["operator"].strip().lower(), r["second_operator"].strip().lower()} - {""}
    if name.lower() in earlier:
        return jsonify(error=f"{name} already read this scan - another person has to read it."), 409
    a = parse_answer(d)
    note = " / ".join(x for x in (r["notes"], a["note"]) if x)
    if r["status"] == "second":
        kw = dict(second_operator=name, second_label=a["label"], second_result=a["text"],
                  second_at=now(), second_seconds=d.get("seconds", ""), notes=note)
        if a["label"] == "review":
            return jsonify(public(store.update(scan_id, **kw, status="expert")))
    else:
        kw = dict(expert_operator=name, expert_label=a["label"], expert_result=a["text"],
                  expert_at=now(), notes=note)
    r = store.update(scan_id, **kw, final_label=a["label"], final_result=a["text"],
                     verdict=_verdict(a["label"], r["ai_label"]), reviewed_at=now(),
                     status="retake" if a["label"] == "retake" else "done")
    models.maybe_autotrain()
    return jsonify(public(r))


@app.post("/api/scan/<scan_id>/reopen")
def reopen(scan_id):
    """Undo "repeat test" marked by mistake by the first reader: back to the queue."""
    r = store.get(scan_id)
    if not r:
        abort(404)
    if r["status"] != "retake" or r["second_label"]:
        return jsonify(error="Only a scan the first reader marked for retake can be returned."), 409
    clear = [k for k in r if k.startswith(("human_", "second_", "expert_"))] + [
        "operator", "auto_match", "verdict", "final_label", "final_result", "notes",
        "reviewed_at", "route"]
    store.update(scan_id, **{k: "" for k in clear}, status="pending")
    return jsonify(public(store.get(scan_id)))


@app.get("/api/records")
def records():
    return jsonify([public(r) for r in reversed(store.all())])


@app.get("/api/stats")
def stats():
    rows = [r for r in store.all() if r["human_label"] and r["status"] != "retake"]
    n = len(rows)
    match = sum(r["auto_match"] == "yes" for r in rows)
    ok = sum(r["verdict"] == "correct" for r in rows)
    judged = sum(r["verdict"] in ("correct", "incorrect") for r in rows)
    secs = [float(r["human_seconds"]) for r in rows if r["human_seconds"]]
    return jsonify(total=len(store.all()), answered=n,
                   pending=sum(r["status"] == "pending" for r in store.all()),
                   retake=sum(r["status"] == "retake" for r in store.all()),
                   second=sum(r["status"] in ("second", "expert") for r in store.all()),
                   match_rate=round(match / n, 3) if n else None,
                   correct_rate=round(ok / judged, 3) if judged else None,
                   avg_seconds=round(sum(secs) / len(secs), 1) if secs else None,
                   model=bool(models.model), model_version=models.active)


@app.get("/api/info")
def info():
    return jsonify(data_dir=DATA, inbox=INBOX, records=store.path, model=bool(models.model))


@app.post("/api/open-inbox")
def open_inbox():
    """Open the scanner drop folder in Finder / Explorer."""
    opener = {"darwin": ["open"], "win32": ["explorer"]}.get(sys.platform, ["xdg-open"])
    try:
        subprocess.Popen(opener + [INBOX])
    except Exception as e:
        return jsonify(ok=False, error=str(e)), 500
    return jsonify(ok=True)


# --------------------------------------------------------------------------- #
# model updates (semi-automatic: training is automatic, activation needs approval)
# --------------------------------------------------------------------------- #
def _name(d):
    name = (d.get("name") or "").strip()
    if not name:
        abort(400, "name required")
    return name


@app.get("/api/model/status")
def model_status():
    return jsonify(models.summary())


@app.post("/api/model/train")
def model_train():
    started = models.start_training(trigger="Manual: " + (request.get_json(silent=True) or {}).get("name", ""))
    return jsonify(started=started, state=models.state)


@app.post("/api/model/approve")
def model_approve():
    d = request.get_json(force=True)
    try:
        info = models.approve(d["version"], _name(d), d.get("note", ""))
    except ValueError as e:
        return jsonify(error=str(e)), 400
    return jsonify(ok=True, active=info["version"])


@app.post("/api/model/reject")
def model_reject():
    d = request.get_json(force=True)
    try:
        models.reject(d["version"], _name(d), d.get("reason", ""))
    except ValueError as e:
        return jsonify(error=str(e)), 400
    return jsonify(ok=True)


@app.post("/api/model/settings")
def model_settings():
    d = request.get_json(force=True)
    models.set_threshold(d.get("threshold", 200))
    return jsonify(ok=True, threshold=models.reg["threshold"])


# --------------------------------------------------------------------------- #
# export: a short, readable report for the lab + the full technical file
# --------------------------------------------------------------------------- #
REPORT_COLUMNS = ["Test set", "Sample", "Date & time", "First reader", "First reader result",
                  "Computer result", "Second reader", "Second reader result", "Final result",
                  "Status", "Notes"]
STATUS_TEXT = {"pending": "Not read yet", "answered": "Awaiting approval",
               "second": "Awaiting second reader", "expert": "Awaiting expert",
               "done": "Final", "retake": "Repeat test"}


def report_rows():
    rows = store.all()
    per_sheet = {}
    for r in rows:
        if r["sheet_id"]:
            per_sheet[r["sheet_id"]] = per_sheet.get(r["sheet_id"], 0) + 1
    out = []
    for r in rows:
        st = r["status"]
        sample = f"{r['sheet_position']}/{per_sheet[r['sheet_id']]}" if r["sheet_id"] else r["sample_id"]
        hidden = st in BLIND            # blinding also holds in the file
        second = r["second_result"]
        if r["expert_result"]:
            second += f" → expert ({r['expert_operator']}): {r['expert_result']}"
        out.append({
            "Test set": r["sheet_id"] or "—",
            "Sample": sample,
            "Date & time": r["scanned_at"],
            "First reader": "" if hidden else r["operator"],
            "First reader result": "Hidden until final" if hidden and st != "pending"
                                   else "" if st == "pending" else r["human_result"],
            "Computer result": ("Hidden until read" if st == "pending" else "Hidden until final") if hidden
                               else "Not shown (repeat test)" if st == "retake"
                               else computer_text(r["ai_label"]),
            "Second reader": "" if hidden else r["second_operator"],
            "Second reader result": "" if hidden else second,
            "Final result": r["final_result"] if st in ("done", "retake") else "",
            "Status": STATUS_TEXT.get(st, st),
            "Notes": "" if hidden else r["notes"],
        })
    return out


def write_report(path):
    import csv
    with open(path, "w", newline="", encoding="utf-8-sig") as f:      # BOM: Excel shows Hebrew correctly
        w = csv.DictWriter(f, fieldnames=REPORT_COLUMNS)
        w.writeheader()
        w.writerows(report_rows())


@app.get("/api/export.csv")
def export():
    tmp = os.path.join(STORAGE, "_report.csv")
    write_report(tmp)
    resp = send_file(tmp, as_attachment=True, mimetype="text/csv",
                     download_name=f"second_look_report_{time.strftime('%Y%m%d_%H%M')}.csv")
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/api/export-full.csv")
def export_full():
    return send_file(store.path, as_attachment=True,
                     download_name=f"second_look_full_data_{time.strftime('%Y%m%d_%H%M')}.csv")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    threading.Thread(target=watch_inbox, daemon=True).start()
    print(f"Second Look running: http://localhost:{a.port}   (drop scans into {INBOX})")
    print("model:", f"version {models.active}" if models.model else "rule-based (no model yet)")
    if not a.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(f"http://localhost:{a.port}")).start()
    app.run(host="127.0.0.1", port=a.port, debug=False, threaded=True)
