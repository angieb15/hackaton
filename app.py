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
    ai_label, conf, src, top3, ml, ver = rl, res.confidence, "rules", {}, "", "rules"
    gm = models.model
    if gm is not None:
        ml, mconf, top3 = gm.predict(img)
        ai_label, conf, src, ver = ml, mconf, "model", models.active
    row = dict(
        scan_id=scan_id, sheet_id=sheet_id, sheet_position=position,
        sample_id=sample_id or os.path.splitext(os.path.basename(path))[0],
        image_file=scan_id + ".png", original_file=orig, scanned_at=now(),
        computer_result=text(ai_label),
        ai_label=ai_label, ai_call=text(ai_label), ai_category=res.category,
        ai_confidence=round(conf, 3), ai_source=src, ai_rule_label=rl, ai_model_label=ml,
        ai_top3=json.dumps(top3, ensure_ascii=False), ai_model_version=ver,
        ai_reasons=" | ".join(res.reasons), status="pending",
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
def public(r: dict) -> dict:
    """What the browser may see. The computer's answer is withheld until the
    human answered - blinding is enforced on the server, not only in the UI."""
    keep = ["scan_id", "sheet_id", "sheet_position", "sample_id", "image_file", "original_file", "scanned_at", "status",
            "operator", "human_detected", "human_label", "human_other_text", "human_at",
            "auto_match", "verdict", "final_label", "notes", "reviewed_at",
            "human_edited", "human_first_label", "human_result", "final_result"]
    out = {k: r.get(k, "") for k in keep}
    out["human_text"] = LABEL_TEXT.get(r.get("human_label", ""), r.get("human_label", ""))
    out["final_text"] = LABEL_TEXT.get(r.get("final_label", ""), r.get("final_label", ""))
    out["human_first_text"] = text(r.get("human_first_label", ""))
    if r.get("human_label") and r.get("status") != "pending":
        out["computer_result"] = r.get("computer_result", "")
        out.update({k: r[k] for k in r if k.startswith("ai_")})
        out["ai_top3"] = json.loads(r["ai_top3"] or "{}")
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
    if not r or not r["human_label"] or r["status"] == "pending":
        abort(403)                                     # no peeking before answering
    return send_from_directory(ANNOT, fn)


@app.get("/api/labels")
def labels():
    return jsonify(LABEL_TEXT)


@app.get("/api/queue")
def queue():
    rows = store.all()
    pending = [public(r) for r in rows if r["status"] == "pending"]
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
        "status": r["status"], "human_text": text(r["human_label"])} for r in rows],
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


@app.post("/api/scan/<scan_id>/human")
def human(scan_id):
    r = store.get(scan_id)
    if not r:
        abort(404)
    if r["human_label"]:
        return jsonify(public(r))                       # answer is final once given
    d = request.get_json(force=True)
    detected = d.get("detected")                       # yes / no / unclear / retake
    label = {"no": "negative", "unclear": "review", "retake": "retake"}.get(detected, d.get("label", ""))
    if not label:
        abort(400)
    if label == "retake":
        # image not usable: not compared, not counted, not used for training
        r = store.update(scan_id, operator=d.get("operator", ""), human_detected=detected,
                         human_label=label, human_at=now(), human_seconds=d.get("seconds", ""),
                         human_result=text(label), auto_match="", final_label="retake",
                         final_result=text("retake"), reviewed_at=now(), status="retake")
        return jsonify(public(r))
    r = store.update(scan_id, operator=d.get("operator", ""), human_detected=detected,
                     human_label=label, human_other_text=d.get("other_text", ""),
                     human_result=_human_text(label, d.get("other_text", "")),
                     human_at=now(), human_seconds=d.get("seconds", ""),
                     auto_match="yes" if label == r["ai_label"] else "no",
                     status="answered")
    return jsonify(public(r))


def _human_text(label, other=""):
    return f"{text(label)}: {other}" if label == "other" and other else text(label)


@app.post("/api/scan/<scan_id>/edit-human")
def edit_human(scan_id):
    """Correct the reading after the computer's answer was revealed. The first
    (blind) answer is kept in human_first_label so the comparison stays honest."""
    r = store.get(scan_id)
    if not r or not r["human_label"] or r["status"] == "retake":
        abort(400)
    d = request.get_json(force=True)
    detected = d.get("detected")
    label = {"no": "negative", "unclear": "review"}.get(detected, d.get("label", ""))
    if not label or label == "retake":
        abort(400)
    first = r["human_first_label"] or r["human_label"]
    kw = dict(human_detected=detected, human_label=label,
              human_other_text=d.get("other_text", ""),
              human_result=_human_text(label, d.get("other_text", "")),
              human_first_label=first, human_edited="yes" if label != first else "",
              auto_match="yes" if label == r["ai_label"] else "no")
    if r["status"] == "done" and r["final_label"] == r["human_label"]:
        kw.update(final_label=label, final_result=text(label))   # final followed the reading
    return jsonify(public(store.update(scan_id, **kw)))


@app.post("/api/scan/<scan_id>/reopen")
def reopen(scan_id):
    """Undo "Photo retake needed" (or a reading given by mistake before the
    reveal): the scan goes back to the queue as if never read."""
    r = store.get(scan_id)
    if not r:
        abort(404)
    if r["status"] != "retake":
        return jsonify(error="Only a scan marked for retake can be returned to the queue."), 409
    store.update(scan_id, operator="", human_detected="", human_label="", human_other_text="",
                 human_result="", human_at="", human_seconds="", human_edited="",
                 human_first_label="", auto_match="", verdict="", final_label="",
                 final_result="", notes="", reviewed_at="", status="pending")
    return jsonify(public(store.get(scan_id)))


@app.post("/api/scan/<scan_id>/verdict")
def verdict(scan_id):
    r = store.get(scan_id)
    if not r or not r["human_label"]:
        abort(400)
    d = request.get_json(force=True)
    final = d.get("final_label") or r["human_label"]
    r = store.update(scan_id, verdict=d.get("verdict", ""), final_label=final,
                     final_result=_human_text(final, r["human_other_text"]) if final == r["human_label"] else text(final),
                     notes=d.get("notes", ""), reviewed_at=now(), status="done")
    models.maybe_autotrain()            # semi-automatic: trains a candidate, never activates it
    return jsonify(public(r))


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
REPORT_COLUMNS = ["Test set", "Sample", "Date & time", "Interpreter",
                  "Lab worker result", "Computer result", "Final result", "Notes"]


def report_rows():
    rows = store.all()
    per_sheet = {}
    for r in rows:
        if r["sheet_id"]:
            per_sheet[r["sheet_id"]] = per_sheet.get(r["sheet_id"], 0) + 1
    out = []
    for r in rows:
        read = r["status"] != "pending"
        if r["sheet_id"]:
            sample = f"{r['sheet_position']}/{per_sheet[r['sheet_id']]}"
        else:
            sample = r["sample_id"]
        human = r["human_result"] or _human_text(r["human_label"], r["human_other_text"]) if read else "Not read yet"
        final = r["final_result"] or (text(r["final_label"]) if r["final_label"] else "")
        out.append({
            "Test set": r["sheet_id"] or "—",
            "Sample": sample,
            "Date & time": r["scanned_at"],
            "Interpreter": r["operator"],
            "Lab worker result": human,
            # blinding also holds in the file: no computer answer before the human read it
            "Computer result": (r["computer_result"] or text(r["ai_label"])) if read else "Hidden until read",
            "Final result": final if r["status"] in ("done", "retake") else "",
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
