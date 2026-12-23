"""
Second Look - interpretation station (local web app).

    python app.py                 -> opens http://localhost:8000 in the browser

How a scan flows
----------------
1. The reader takes a photo with the camera from the screen, uploads a file,
   or the scanner saves an image into  inbox/.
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

import hashlib
import queue as fifo
import secrets
import json
import re
import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from collections import Counter
from urllib.parse import quote

import cv2
import numpy as np
from flask import Flask, abort, jsonify, request, send_file, send_from_directory, session
from werkzeug.security import check_password_hash, generate_password_hash

import model as gelmodel
from gel_analyzer import analyze, draw
from sheet import LAYOUTS, SheetNotFound, cut, draw_marks, draw_split
from retrain import ModelManager
from store import LABEL_TEXT, Store, ab_text, canonical, join_abs, now, split_abs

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
CROPS = os.path.join(STORAGE, "crops")          # exactly what the networks received, one per sample
EVIDENCE = os.path.join(STORAGE, "evidence")    # what they found and what the answer depends on
NOT_READ = os.path.join(STORAGE, "photos_not_read")   # camera photos in which the gels were not found
for d in (INBOX, IMAGES, ANNOT, ORIG, SHEETS, CROPS, EVIDENCE, NOT_READ):
    os.makedirs(d, exist_ok=True)

IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
store = Store(os.path.join(STORAGE, "records.csv"))
models = ModelManager(DATA, store, crop_of=lambda r: load_crop(r))      # active model + versions + retraining
app = Flask(__name__, static_folder=os.path.join(RES, "static"), static_url_path="/static")


# ---------------- sign-in: every reading is recorded under the person who is signed in ----------------
# Accounts live next to the records (storage/users.json); passwords are kept only as salted hashes.
# The key that signs the session cookie is made once per station and never leaves it.
USERS_FILE = os.path.join(STORAGE, "users.json")
_KEY_FILE = os.path.join(STORAGE, ".session_key")
if not os.path.exists(_KEY_FILE):
    with open(_KEY_FILE, "wb") as f:
        f.write(secrets.token_bytes(32))
    try:
        os.chmod(_KEY_FILE, 0o600)
    except OSError:
        pass
with open(_KEY_FILE, "rb") as f:
    app.secret_key = f.read()
app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Strict")
_users_lock = threading.Lock()
_failed = {}                    # username -> (failures, locked until) : slows down password guessing


def _load_users():
    try:
        with open(USERS_FILE, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _save_users(users):
    tmp = USERS_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(users, f, ensure_ascii=False, indent=1)
    os.replace(tmp, USERS_FILE)


def current_user():
    u = session.get("user")
    rec = _load_users().get(u) if u else None
    return {"username": u, "name": rec["name"]} if rec else None


_OPEN = {"/api/auth/state", "/api/auth/login", "/api/auth/register", "/api/auth/logout", "/api/me"}


@app.before_request
def _need_sign_in():
    path = request.path
    guarded = path.startswith(("/api/", "/images/", "/annotated/", "/sheets/"))
    if guarded and path not in _OPEN and not current_user():
        return jsonify(error="Please sign in."), 401


@app.get("/api/auth/state")
def auth_state():
    return jsonify(has_users=bool(_load_users()))


@app.get("/api/me")
def me():
    return jsonify(user=current_user())


@app.post("/api/auth/login")
def login():
    d = request.get_json(force=True) or {}
    username = (d.get("username") or "").strip().lower()
    n, until = _failed.get(username, (0, 0))
    if time.time() < until:
        return jsonify(error=f"Too many attempts. Try again in {int(until - time.time()) + 1} seconds."), 429
    u = _load_users().get(username)
    if not u or not check_password_hash(u["hash"], d.get("password") or ""):
        n += 1
        _failed[username] = (n, time.time() + 30 if n >= 5 else 0)
        return jsonify(error="Wrong username or password."), 401
    _failed.pop(username, None)
    session.clear()
    session["user"] = username
    return jsonify(user=current_user())


@app.post("/api/auth/register")
def register():
    d = request.get_json(force=True) or {}
    name = " ".join((d.get("name") or "").split())[:60]
    username = (d.get("username") or "").strip().lower()
    password = d.get("password") or ""
    if not name:
        return jsonify(error="Enter your full name."), 400
    if not re.fullmatch(r"[a-z0-9._\-]{3,30}", username):
        return jsonify(error="Username: 3-30 letters or digits (English), no spaces."), 400
    if len(password) < 6:
        return jsonify(error="Password: at least 6 characters."), 400
    with _users_lock:
        users = _load_users()
        if username in users:
            return jsonify(error="This username is taken."), 409
        users[username] = {"name": name, "hash": generate_password_hash(password), "created": now()}
        _save_users(users)
    session.clear()
    session["user"] = username
    return jsonify(user=current_user())


@app.post("/api/auth/logout")
def logout():
    session.clear()
    return jsonify(ok=True)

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
DEFAULT_SETTINGS = {"input_mode": "sheet", "layout": "if9", "camera": ""}      # camera: the one chosen last


def load_settings():
    s = dict(DEFAULT_SETTINGS)
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            s.update(json.load(f))
    except (OSError, ValueError):
        pass
    if s["layout"] not in LAYOUTS:
        s["layout"] = "if9"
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


UNSURE_TEXT = {"not an IFE sample": "Unclear · not recognised as an IFE sample",
               "unreliable gel alignment": "Unclear · the samples were not located precisely"}


def computer_answer(label, antibodies, unsure=""):
    """The same with every antibody named: "Positive · IgG κ + λ only"."""
    if label == "biclonal" and antibodies:
        return "Positive · " + " + ".join(ab_text(h, l) for h, l in antibodies)
    return UNSURE_TEXT.get(unsure) or computer_text(label)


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


def _crop_file(scan_id):
    return os.path.join(CROPS, scan_id + ".png")


def load_crop(r):
    """What the networks received for this record (RGB). Samples scanned before this model have no
    such picture: it is cut again from the saved sheet, so that the lab's earlier work still counts."""
    f = _crop_file(r["scan_id"])
    if not os.path.exists(f) and r["sheet_id"]:
        meta, img = _sheet_meta(r["sheet_id"]), cv2.imread(os.path.join(SHEETS, r["sheet_id"] + ".png"))
        if not meta or img is None or meta.get("layout") != "if9":
            return None
        found = gelmodel.find_gel(img)
        if not found:
            return None
        for x in _sheet_rows(r["sheet_id"]):
            crop = gelmodel.crop_gel(found[0], found[1], int(x["sheet_position"]))
            if not os.path.exists(_crop_file(x["scan_id"])):
                cv2.imwrite(_crop_file(x["scan_id"]), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
    img = cv2.imread(f)
    return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _answer_fields(scan_id, cell, m):
    """The model's answer `m` as fields of the record, and the picture with its marks."""
    cv2.imwrite(_crop_file(scan_id), cv2.cvtColor(cell["crop"], cv2.COLOR_RGB2BGR))
    category = {"negative": "negative", "review": "review", "biclonal": "biclonal"}.get(m.label, "monoclonal")
    return dict(
        computer_result=computer_answer(m.label, m.antibodies, m.why_unsure),
        ai_label=m.label, ai_call=text(m.label), ai_category=category, ai_confidence=m.confidence,
        ai_source="model", ai_rule_label="", ai_model_label=m.label, ai_model_version=models.active,
        ai_top3=json.dumps(m.top, ensure_ascii=False), ai_scores=json.dumps(m.scores), ai_unsure=m.why_unsure,
        ai_antibodies=m.antibody_text, ai_votes=f"{m.votes}/{m.networks}" if m.networks else "",
        ai_reasons=" | ".join(m.reasons), ai_band=json.dumps(m.band, ensure_ascii=False)), gelmodel.draw(cell["image"], m.band)


def ingest(path: str, cell: dict, reading=None, sample_id: str = "", sheet_id: str = "", source: str = "") -> dict:
    """One sample -> one row. `cell` is a sample cut by sheet.cut(), `reading` the model's answer."""
    img = cell["image"]
    # never reuse a number whose picture is still on disk (e.g. after "delete all data")
    scan_id = store.next_id(taken=lambda sid: os.path.exists(os.path.join(IMAGES, sid + ".png")))
    if sheet_id:
        orig = sheet_id + ".png"                       # original = the whole sheet
    else:
        ext = os.path.splitext(path)[1].lower()
        shutil.copy2(path, os.path.join(ORIG, scan_id + ext))
        orig = os.path.basename(path)
    cv2.imwrite(os.path.join(IMAGES, scan_id + ".png"), img)      # browser-friendly copy
    row = dict(
        scan_id=scan_id, sheet_id=sheet_id, sheet_position=cell["position"] if sheet_id else "",
        sample_id=sample_id or os.path.splitext(os.path.basename(path))[0],
        image_file=scan_id + ".png", original_file=orig, scanned_at=now(), sample_kind=cell["kind"], source=source, status="pending")
    if reading is not None:
        fields, annotated_img = _answer_fields(scan_id, cell, reading)
        row.update(fields)
    else:                       # the networks could not be loaded: simple interpretation rules
        res = analyze(img)
        rl, annotated_img = rule_label(res), draw(img, res, caption=False)
        row.update(
            computer_result=computer_text(rl), ai_label=rl, ai_call=text(rl), ai_category=res.category,
            ai_confidence=round(res.confidence, 3), ai_source="rules", ai_rule_label=rl, ai_model_version="rules",
            ai_top3="{}", ai_reasons=" | ".join(res.reasons),
            ai_band=json.dumps(band_mark(res, rl, img.shape[1], img.shape[0])))
    cv2.imwrite(os.path.join(ANNOT, scan_id + ".png"), annotated_img)
    return store.add(row)


def _read_cells(cells):
    """The model's answers for the samples of one picture, all in one go."""
    if models.model is None:
        return [None] * len(cells)
    return models.model.read([c["crop"] for c in cells], cells[0]["kind"], cells[0]["reliable"])


# --------------------------------------------------------------------------- #
# evidence: worked out in the background right after a scan (about a second per
# sample), so that it is ready when the reader has answered. It is never sent before.
# --------------------------------------------------------------------------- #
_evidence_jobs = fifo.Queue()
_evidence_lock = threading.Lock()


def evidence_for(r):
    """The evidence behind one stored answer, or None (e.g. scanned with an earlier engine)."""
    f = _crop_file(r["scan_id"])
    if r["ai_source"] != "model" or not os.path.exists(f):
        return None
    out = os.path.join(EVIDENCE, r["scan_id"] + ".json")
    with open(f, "rb") as h:                          # ties the evidence to this very picture and model
        key = hashlib.md5(h.read()).hexdigest() + "-" + r["ai_model_version"]
    with _evidence_lock:
        try:
            with open(out, encoding="utf-8") as h:
                d = json.load(h)
            if d["key"] == key:
                return d
        except (OSError, ValueError, KeyError):
            pass
        gm, crop = models.get(r["ai_model_version"]), load_crop(r)
        if gm is None or crop is None:
            return None
        d = {"key": key} | gm.evidence(crop, r["sample_kind"] or "gel")
        if store.get(r["scan_id"]):                   # deleted in the meantime: leave nothing behind
            with open(out + ".tmp", "w", encoding="utf-8") as h:
                json.dump(d, h, ensure_ascii=False)
            os.replace(out + ".tmp", out)
        return d


def _evidence_worker():
    while True:
        r = store.get(_evidence_jobs.get())
        try:
            if r:
                evidence_for(r)
        except Exception as e:                        # it is worked out again when somebody asks for it
            print(f"[evidence] {r['scan_id']}: {e}")


threading.Thread(target=_evidence_worker, daemon=True).start()


def clean_name(filename: str) -> str:
    """A readable, file-safe name from the uploaded file: "Run 14 (Meir).jpg" -> "Run_14_Meir"."""
    stem = os.path.splitext(os.path.basename(filename or ""))[0]
    stem = re.sub(r"[^\w\-]+", "_", stem, flags=re.UNICODE).strip("_-")
    return stem[:60]


# file names that say nothing to a person: random codes, camera / phone / scanner defaults
_MEANINGLESS = re.compile(
    r"^([0-9a-f]{8,}|[0-9a-f]{8}([_\-]?[0-9a-f]{4}){3}[_\-]?[0-9a-f]{12}|[\d_\-]+"
    r"|(img|image|dsc|dscn|dcim|pxl|mvimg|photo|picture|pic|scan|scanned|screenshot|screen_shot|whatsapp_image|file|upload|blob)"
    r"([_\-]?[\w\-]*\d[\w\-]*)?)$", re.I)


def next_sheet_id(filename: str = "", chosen: bool = False):
    """The set is named after the file that was uploaded ("Meir run 14.jpg" -> Meir_run_14);
    same name twice -> name_v2, name_v3... A file name that means nothing (a random code
    such as 0af44bd913ab, IMG_1234, a date) -> a simple running number: Sheet-1, Sheet-2...
    `chosen`: a person typed the name, so it is kept as it is, numbers too."""
    taken = {r["sheet_id"] for r in store.all()} | {
        os.path.splitext(f)[0] for f in os.listdir(SHEETS)} | {
        os.path.splitext(f)[0] for f in os.listdir(ORIG)}
    base = clean_name(filename)
    if base and not chosen and _MEANINGLESS.match(base):
        base = ""
    if base:
        if base not in taken:
            return base
        n = 2
        while f"{base}_v{n}" in taken:
            n += 1
        return f"{base}_v{n}"
    n = 1 + max([int(m.group(1)) for t in taken if (m := re.fullmatch(r"Sheet-(\d+)", t))], default=0)
    return f"Sheet-{n}"


def _save_sheet_meta(sheet_id, layout, cells, name, source=""):
    with open(os.path.join(SHEETS, sheet_id + ".json"), "w", encoding="utf-8") as f:
        json.dump({"sheet_id": sheet_id, "layout": layout, "file": name, "boxes": [c["box"] for c in cells],
                   "quads": [c.get("quad") for c in cells], "source": source, "at": now()}, f)


def _store_cells(sheet_id, layout, cells, name, source=""):
    _save_sheet_meta(sheet_id, layout, cells, name, source)
    rows = [ingest(name, c, m, f"{sheet_id}-{c['position']}", sheet_id, source) for c, m in zip(cells, _read_cells(cells))]
    for r in rows:
        _evidence_jobs.put(r["scan_id"])
    return rows


def ingest_sheet(path: str, layout: str | None = None, sheet_id: str = "", source: str = "") -> list:
    """A test-set sheet (9 samples): keep the whole sheet, cut it into single
    gels and analyse each one separately. A camera photo is accepted only if the gels
    themselves were found in it (else SheetNotFound): it can simply be taken again."""
    img = cv2.imread(path)
    if img is None:
        raise ValueError("cannot read image")
    layout = layout or load_settings()["layout"]
    # a 9 IF sheet is cut by the position of its gels (and turned upright); anything else by finding the gaps
    layout, img, cells = cut(img, "if9" if source == "camera" else "auto" if layout in ("if9", "3x3") else layout)
    sheet_id = sheet_id or next_sheet_id(path)
    shutil.copy2(path, os.path.join(ORIG, sheet_id + os.path.splitext(path)[1].lower()))
    cv2.imwrite(os.path.join(SHEETS, sheet_id + ".png"), img)
    return _store_cells(sheet_id, layout, cells, os.path.basename(path), source)


def ingest_any(path, sample_id="", mode=None, source=""):
    mode = mode or load_settings()["input_mode"]
    if mode == "sheet":
        return ingest_sheet(path, source=source)
    img = cv2.imread(path)
    if img is None:
        raise ValueError("cannot read image")
    _, _, cells = cut(img, "1x1")
    r = ingest(path, cells[0], _read_cells(cells)[0], sample_id, source=source)
    _evidence_jobs.put(r["scan_id"])
    return [r]


def reread_unread():
    """After a change of engine: samples that nobody has read yet are read again by the networks, so that
    their answers come with names and evidence. Samples that were read keep the answer they were compared with."""
    if models.model is None:
        return
    sheets = {}
    for r in store.all():
        if r["sheet_id"]:
            sheets.setdefault(r["sheet_id"], []).append(r)
    for sid, rows in sheets.items():
        old = {int(r["sheet_position"]): r["scan_id"] for r in rows
               if r["status"] == "pending" and models.get(r["ai_model_version"]) is None}
        if not old:
            continue
        try:
            meta, img = _sheet_meta(sid), cv2.imread(os.path.join(SHEETS, sid + ".png"))
            layout, upright, cells = cut(img, meta["layout"])
            if len(cells) != len(rows) or len(old) < len(rows) and not np.array_equal(upright, img):
                continue                                    # other samples, or other numbers, than the ones already read
            for c, m in zip(cells, _read_cells(cells)):
                sid1 = old.get(c["position"])
                if not sid1 or store.get(sid1)["status"] != "pending":
                    continue
                fields, marked = _answer_fields(sid1, c, m)
                cv2.imwrite(os.path.join(IMAGES, sid1 + ".png"), c["image"])
                cv2.imwrite(os.path.join(ANNOT, sid1 + ".png"), marked)
                store.update(sid1, sample_kind=c["kind"], **fields)
                _evidence_jobs.put(sid1)
            cv2.imwrite(os.path.join(SHEETS, sid + ".png"), upright)
            _save_sheet_meta(sid, layout, cells, meta.get("file", ""), meta.get("source", ""))
        except Exception as e:                              # the earlier answers stay
            print(f"[reread] {sid}: {e}")


def watch_inbox():
    """Scanner drop folder. Waits until a file stops growing, then ingests it."""
    reread_unread()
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
                        ingest_any(p, source="scanner")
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
BLIND = ("pending",)      # not read yet: the computer's answer stays hidden


def public(r: dict) -> dict:
    """What the browser may see - blinding is enforced on the server, not only in the UI.
    * before the first reading: nothing but the image
    * a scan sent for repeat test: the model answer is never shown"""
    st = r.get("status", "")
    out = {k: r.get(k, "") for k in ("scan_id", "sheet_id", "sheet_position", "sample_id",
                                      "image_file", "original_file", "scanned_at", "status")}
    if st in BLIND:
        return out
    out.update({k: r.get(k, "") for k in (
        "operator", "human_detected", "human_label", "human_at", "human_result", "human_edited",
        "human_first_label", "human_rare", "human_reason", "human_issue", "notes",
        "auto_match", "verdict", "final_label", "final_result", "reviewed_at")})
    out["antibodies"] = split_abs(r.get("human_antibodies"))
    out["human_first_text"] = text(r.get("human_first_label", ""))
    out["final_text"] = r.get("final_result") or text(r.get("final_label", ""))
    if st in ("answered", "done"):
        out["computer_result"] = r.get("computer_result", "")
        out.update({k: r[k] for k in r if k.startswith("ai_")})
        out["ai_top3"] = json.loads(r["ai_top3"] or "{}")
        out["ai_band"] = json.loads(r["ai_band"] or "null")
        out["ai_reasons"] = [x for x in r["ai_reasons"].split(" | ") if x]
        mine, model = set(split_abs(r["human_antibodies"])), set(split_abs(r["ai_antibodies"]))
        out["shared"] = [ab_text(h, l) for h, l in canonical(mine & model)] if r["auto_match"] == "no" else []
        out["has_evidence"] = r["ai_source"] == "model" and os.path.exists(_crop_file(r["scan_id"]))
        out["final_antibodies"] = r["final_antibodies"]
        out["annotated"] = f"/annotated/{r['scan_id']}.png?v={quote(r.get('scanned_at', ''))}"
    return out


@app.after_request
def _no_image_cache(resp):
    if request.path.startswith(("/images/", "/annotated/", "/sheets/")):
        resp.headers["Cache-Control"] = "no-store, max-age=0"
    return resp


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


@app.get("/api/scan/<scan_id>/evidence")
def scan_evidence(scan_id):
    """What the networks saw and what their answer depends on - only after the person has answered."""
    r = store.get(scan_id)
    if not r:
        abort(404)
    if r["status"] not in ("answered", "done"):
        abort(403)
    d = evidence_for(r)
    return jsonify(d) if d else (jsonify(error="No evidence is available for this scan."), 404)


@app.get("/api/labels")
def labels():
    return jsonify(LABEL_TEXT)


@app.get("/api/queue")
def queue():
    rows = store.all()
    me = (request.args.get("me") or "").strip().lower()
    size = Counter(r["sheet_id"] for r in rows if r.get("sheet_id"))    # samples on each sheet
    pending = []
    for r in sorted((r for r in rows if r["status"] in BLIND),          # first readings first
                    key=lambda r: BLIND.index(r["status"])):
        p = public(r)
        p["mine"] = False
        p["sheet_size"] = size.get(r.get("sheet_id"), 0)
        pending.append(p)
    return jsonify(pending=pending, total=len(rows), model=bool(models.model),
                   model_version=models.active, confirm_first=(to_confirm() or {}).get("scan_id", ""),
                   candidate_waiting=bool(models.pending_candidate()))


def to_confirm(scan_id=""):
    """The sample this reader has read but whose computer answer they have not judged yet (or None).
    Until it is judged, no other sample can be read."""
    u = current_user()
    return next((r for r in store.all() if u and r["status"] == "answered" and r["operator"] == u["name"]
                 and r["scan_id"] != scan_id), None)


@app.get("/api/scan/<scan_id>")
def get_scan(scan_id):
    r = store.get(scan_id)
    if not r:
        abort(404)
    first = to_confirm(scan_id) if r["status"] == "pending" else None
    return jsonify({**public(r), **({"confirm_first": first["scan_id"]} if first else {})})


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
            out += [public(r) for r in ingest_any(tmp, request.form.get("sample_id", ""), mode, "upload")]
        except ValueError as e:
            return jsonify(error=f"{f.filename}: {e}"), 400
        finally:
            os.remove(tmp)
    return jsonify(out)


@app.post("/api/capture")
def capture():
    """A photo taken with the station's camera: cut by the position of its gels, read, and queued like any
    other sheet. Every photo is kept (storage/originals/), so that it can teach the model once the reader has
    given the final diagnoses. If the gels are not found nothing is queued and the reader takes it again;
    that photo is kept too (storage/photos_not_read/)."""
    photo = request.files.get("photo")
    img = cv2.imdecode(np.frombuffer(photo.read(), np.uint8), cv2.IMREAD_COLOR) if photo else None
    if img is None:
        return jsonify(error="The camera sent no picture. Try again."), 400
    # "photo_<time>" says nothing to a person -> the sheet is called Sheet-1, Sheet-2 ... unless it was named
    stamp = f"photo_{time.strftime('%Y%m%d_%H%M%S')}_{secrets.token_hex(2)}"
    tmpdir = os.path.join(STORAGE, "_upload")
    os.makedirs(tmpdir, exist_ok=True)
    tmp = os.path.join(tmpdir, stamp + ".png")
    cv2.imwrite(tmp, img)
    name = (request.form.get("name") or "").strip()
    try:
        rows = ingest_sheet(tmp, sheet_id=next_sheet_id(name + ".", chosen=True) if clean_name(name + ".") else "", source="camera")
    except SheetNotFound:
        shutil.copy2(tmp, os.path.join(NOT_READ, stamp + ".png"))
        return jsonify(error="The nine gels were not found in this photo. Check that the whole sheet is in the picture, "
                             "lies flat and is in focus, then take it again."), 422
    finally:
        os.remove(tmp)
    sheet_id = rows[0]["sheet_id"]
    quads = np.float32(_sheet_meta(sheet_id)["quads"])
    return jsonify(sheet_id=sheet_id, samples=[public(r) for r in rows],
                   # said at once, while the sheet is still under the camera
                   sure=not any("alignment" in r["ai_unsure"] for r in rows),
                   small=bool(np.linalg.norm(quads[:, 1] - quads[:, 0], axis=1).mean() < SMALL_SAMPLE))


SMALL_SAMPLE = 240       # px across one sample; below this faint bands start to get lost and more answers are "Unclear"


@app.route("/api/settings", methods=["GET", "POST"])
def settings():
    s = load_settings()
    if request.method == "POST":
        d = request.get_json(force=True)
        if d.get("input_mode") in ("sheet", "single"):
            s["input_mode"] = d["input_mode"]
        if d.get("layout") in LAYOUTS:
            s["layout"] = d["layout"]
        if isinstance(d.get("camera"), str):
            s["camera"] = d["camera"][:200]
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
        "status": r["status"], "image_file": r["image_file"], "scanned_at": r["scanned_at"],
        # only after the person has read the sample (keeps the first reading blind)
        "agree": r["auto_match"] if r["status"] != "pending" else "",
        "final_label": r["final_label"] if r["status"] in ("done", "retake") else "",
        "result": r["final_result"] if r["status"] in ("done", "retake") else ""} for r in rows],
        can_resplit=all(r["status"] == "pending" for r in rows))


@app.get("/sheets/<sheet_id>.png")
def sheet_image(sheet_id):
    return send_from_directory(SHEETS, sheet_id + ".png")


@app.get("/sheets/<sheet_id>/preview.png")
def sheet_preview(sheet_id):
    """The whole sheet with the cut lines and sample numbers, and the computer's marks on the
    samples that were already read (never on the others)."""
    meta = _sheet_meta(sheet_id)
    img = cv2.imread(os.path.join(SHEETS, sheet_id + ".png"))
    if meta is None or img is None:
        abort(404)
    quads = meta.get("quads") or [None] * len(meta["boxes"])
    cells = [{"position": i + 1, "box": b, "quad": q} for i, (b, q) in enumerate(zip(meta["boxes"], quads))]
    for x in _sheet_rows(sheet_id):
        if x["status"] in ("answered", "done") and x["ai_antibodies"]:
            draw_marks(img, cells[int(x["sheet_position"]) - 1], json.loads(x["ai_band"] or "null"))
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
    try:
        layout, img, cells = cut(img, layout)           # first the cut: if it fails, nothing is lost
    except SheetNotFound as e:
        return jsonify(error=str(e)), 409
    store.remove([r["scan_id"] for r in rows])
    for r in rows:
        _drop_files(r)
    cv2.imwrite(os.path.join(SHEETS, sheet_id + ".png"), img)
    new = _store_cells(sheet_id, layout, cells, meta.get("file", ""), meta.get("source", ""))
    return jsonify(ok=True, samples=[public(r) for r in new])


# --------------------------------------------------------------------------- #
# readings: blind human reading -> comparison -> "was the computer correct?"
# --------------------------------------------------------------------------- #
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


def same_answer(label, antibodies, r):
    """Did the reader and the computer give the same answer? With several antibodies: all of them the same."""
    if label != r["ai_label"]:
        return "no"
    if label == "biclonal" and r["ai_antibodies"]:          # an earlier engine only said "more than one"
        return "yes" if set(antibodies) == set(split_abs(r["ai_antibodies"])) else "no"
    return "yes"


def parse_final(d, r):
    """The final diagnosis chosen on the screen -> (label, antibodies, text).
    "ab:G-K;--L" names several antibodies; anything else is a label from the list."""
    human, model = split_abs(r["human_antibodies"]), split_abs(r["ai_antibodies"])
    final = d.get("final_label") or ("ab:" + join_abs(human) if len(human) > 1 else r["human_label"])
    if final.startswith("ab:"):
        abs_ = split_abs(final[3:])
        if set(abs_) not in (set(human), set(model)) or len(abs_) < 2:
            abort(400)
        return "biclonal", abs_, r["human_result"] if set(abs_) == set(human) else "Positive · " + " + ".join(ab_text(*a) for a in abs_)
    if final not in LABEL_TEXT:
        abort(400)
    if final == r["human_label"] and final != "biclonal":
        return final, human, r["human_result"]
    return final, [], r["computer_result"] if final == r["ai_label"] and final != "biclonal" else computer_text(final)


def _need_name(d):
    """The reader is whoever is signed in - not a name typed on the page."""
    u = current_user()
    if not u:
        raise BadAnswer("Please sign in.")
    return u["name"]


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
    first = to_confirm(scan_id)
    if first:
        return jsonify(error=f"First confirm the computer's answer for {first['sample_id']}.",
                       confirm_first=first["scan_id"]), 409
    d = request.get_json(force=True)
    name = _need_name(d)
    a = parse_answer(d)
    common = dict(operator=name, human_detected={"neg": "no", "pos": "yes", "unc": "unclear",
                                                 "retake": "retake"}[a["v"]],
                  human_label=a["label"], human_result=a["text"], human_at=now(),
                  human_seconds=d.get("seconds", ""), human_rare="yes" if a["rare"] else "",
                  human_antibodies=join_abs(a["antibodies"]),
                  human_reason=a["why"], human_issue=a["issue"], notes=a["note"])
    if a["label"] == "retake":
        # not usable: repeat test. Not compared, model answer not shown, not used for training
        r = store.update(scan_id, **common, auto_match="", final_label="retake",
                         final_result=a["text"], reviewed_at=now(), status="retake")
        return jsonify(public(r))
    r = store.update(scan_id, **common, auto_match=same_answer(a["label"], a["antibodies"], r),
                     status="answered")
    return jsonify(public(r))


@app.post("/api/scan/<scan_id>/edit-human")
def edit_human(scan_id):
    """Correct the reading after the reveal. The first (blind) answer stays recorded."""
    r = store.get(scan_id)
    if not r or r["status"] not in ("answered", "done"):
        abort(400)
    d = request.get_json(force=True)
    a = parse_answer(d)
    if a["label"] == "retake":
        raise BadAnswer("A photo problem can only be marked before the comparison.")
    first = r["human_first_label"] or r["human_label"]
    edited = a["label"] != first
    r = store.update(scan_id, human_detected={"neg": "no", "pos": "yes", "unc": "unclear"}[a["v"]],
                     human_label=a["label"], human_result=a["text"], human_first_label=first,
                     human_edited="yes" if edited else "", human_rare="yes" if a["rare"] else "",
                     human_antibodies=join_abs(a["antibodies"]),
                     human_reason=a["why"], human_issue="", notes=a["note"] or r["notes"],
                     auto_match=same_answer(a["label"], a["antibodies"], r),
                     status="answered",
                     final_label="", final_antibodies="", final_result="", verdict="", reviewed_at="")
    return jsonify(public(r))


@app.post("/api/scan/<scan_id>/verdict")
def verdict(scan_id):
    """After the comparison: was the computer's identification correct?
    correct / incorrect / inconclusive + final diagnosis + notes."""
    r = store.get(scan_id)
    if not r or r["status"] not in ("answered", "done"):
        abort(400)
    d = request.get_json(force=True)
    v = d.get("verdict")
    if v not in ("correct", "incorrect", "inconclusive"):
        raise BadAnswer("Choose Correct, Incorrect or Inconclusive.")
    final, abs_, final_text = parse_final(d, r)
    r = store.update(scan_id, verdict=v, final_label=final, final_antibodies=join_abs(abs_), final_result=final_text,
                     notes=d.get("notes", r["notes"]), reviewed_at=now(), status="done")
    models.maybe_autotrain()            # semi-automatic: trains a candidate, never activates it
    return jsonify(public(r))


@app.post("/api/scan/<scan_id>/reopen")
def reopen(scan_id):
    """Undo "repeat test" marked by mistake by the first reader: back to the queue."""
    r = store.get(scan_id)
    if not r:
        abort(404)
    if r["status"] != "retake":
        return jsonify(error="Only a scan marked for retake can be returned."), 409
    clear = [k for k in r if k.startswith("human_")] + [
        "operator", "auto_match", "verdict", "final_label", "final_antibodies", "final_result", "notes", "reviewed_at"]
    store.update(scan_id, **{k: "" for k in clear}, status="pending")
    return jsonify(public(store.get(scan_id)))


# --------------------------------------------------------------------------- #
# deleting data (one scan, or everything). Models are kept.
# --------------------------------------------------------------------------- #
def _drop_files(r):
    for folder, fn in ((IMAGES, r["scan_id"] + ".png"), (ANNOT, r["scan_id"] + ".png"),
                       (CROPS, r["scan_id"] + ".png"), (EVIDENCE, r["scan_id"] + ".json")):
        try:
            os.remove(os.path.join(folder, fn))
        except OSError:
            pass
    if not r["sheet_id"]:
        for fn in os.listdir(ORIG):
            if os.path.splitext(fn)[0] == r["scan_id"]:
                os.remove(os.path.join(ORIG, fn))


@app.post("/api/scan/<scan_id>/delete")
def delete_scan(scan_id):
    r = store.get(scan_id)
    if not r:
        abort(404)
    store.remove([scan_id])
    _drop_files(r)
    # last sample of a sheet gone -> the sheet image goes too
    if r["sheet_id"] and not any(x["sheet_id"] == r["sheet_id"] for x in store.all()):
        for fn in os.listdir(SHEETS):
            if fn.startswith(r["sheet_id"]) or fn.startswith("_" + r["sheet_id"]):
                os.remove(os.path.join(SHEETS, fn))
        for fn in os.listdir(ORIG):
            if os.path.splitext(fn)[0] == r["sheet_id"]:
                os.remove(os.path.join(ORIG, fn))
    return jsonify(ok=True)


@app.post("/api/data/delete-all")
def delete_all():
    """Every scan, image, sheet and record. The models (and their approvals) stay."""
    d = request.get_json(force=True)
    if d.get("confirm") != "DELETE":
        return jsonify(error='Type DELETE to confirm.'), 400
    store.remove([r["scan_id"] for r in store.all()])
    for folder in (IMAGES, ANNOT, ORIG, SHEETS, CROPS, EVIDENCE, NOT_READ):
        shutil.rmtree(folder, ignore_errors=True)
        os.makedirs(folder, exist_ok=True)
    for fn in ("_report.csv", "_report.xlsx"):
        try:
            os.remove(os.path.join(STORAGE, fn))
        except OSError:
            pass
    return jsonify(ok=True)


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
REPORT_COLUMNS = ["Test set", "Sample", "Date & time", "Interpreter", "Lab worker result",
                  "Computer result", "Computer correct?", "Final result", "Notes"]
VERDICT_TEXT = {"correct": "Correct", "incorrect": "Incorrect", "inconclusive": "Inconclusive"}


def report_rows():
    rows = store.all()
    per_sheet = {}
    for r in rows:
        if r["sheet_id"]:
            per_sheet[r["sheet_id"]] = per_sheet.get(r["sheet_id"], 0) + 1
    out = []
    for r in rows:
        st = r["status"]
        read = st != "pending"
        out.append({
            "Test set": r["sheet_id"] or "—",
            "Sample": f"{r['sheet_position']}/{per_sheet[r['sheet_id']]}" if r["sheet_id"] else r["sample_id"],
            "Date & time": r["scanned_at"],
            "Interpreter": r["operator"],
            "Lab worker result": r["human_result"] if read else "Not read yet",
            # blinding also holds in the file: no computer answer before the human read it
            "Computer result": "Hidden until read" if not read
                               else "Not shown (repeat test)" if st == "retake"
                               else computer_answer(r["ai_label"], split_abs(r["ai_antibodies"]), r["ai_unsure"]),
            "Computer correct?": VERDICT_TEXT.get(r["verdict"], ""),
            "Final result": r["final_result"] if st in ("done", "retake") else "",
            "Notes": r["notes"],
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


def write_report_xlsx(path, exported_by=None):
    """The same report as an Excel file in the app's colours, with the logo on top."""
    from report_xlsx import write_xlsx
    write_xlsx(path, report_rows(), REPORT_COLUMNS, logo=os.path.join(app.static_folder, "report_logo.png"),
               exported_by=exported_by, stats=stats().get_json())


@app.get("/api/export.xlsx")
def export_xlsx():
    tmp = os.path.join(STORAGE, "_report.xlsx")
    u = current_user()
    write_report_xlsx(tmp, u and u["name"])
    resp = send_file(tmp, as_attachment=True,
                     mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                     download_name=f"second_look_report_{time.strftime('%Y%m%d_%H%M')}.xlsx")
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
