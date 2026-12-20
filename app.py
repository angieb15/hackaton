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
for d in (INBOX, IMAGES, ANNOT, ORIG):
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
def ingest(path: str, sample_id: str = "") -> dict:
    img = cv2.imread(path)
    if img is None:
        raise ValueError("cannot read image")
    scan_id = store.next_id()
    ext = os.path.splitext(path)[1].lower()
    shutil.copy2(path, os.path.join(ORIG, scan_id + ext))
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
        scan_id=scan_id, sample_id=sample_id or os.path.splitext(os.path.basename(path))[0],
        image_file=scan_id + ".png", original_file=os.path.basename(path), scanned_at=now(),
        ai_label=ai_label, ai_call=LABEL_TEXT.get(ai_label, ai_label), ai_category=res.category,
        ai_confidence=round(conf, 3), ai_source=src, ai_rule_label=rl, ai_model_label=ml,
        ai_top3=json.dumps(top3, ensure_ascii=False), ai_model_version=ver,
        ai_reasons=" | ".join(res.reasons), status="pending",
    )
    return store.add(row)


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
                        ingest(p)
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
    keep = ["scan_id", "sample_id", "image_file", "original_file", "scanned_at", "status",
            "operator", "human_detected", "human_label", "human_other_text", "human_at",
            "auto_match", "verdict", "final_label", "notes", "reviewed_at"]
    out = {k: r.get(k, "") for k in keep}
    out["human_text"] = LABEL_TEXT.get(r.get("human_label", ""), r.get("human_label", ""))
    out["final_text"] = LABEL_TEXT.get(r.get("final_label", ""), r.get("final_label", ""))
    if r.get("human_label"):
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
    if not r or not r["human_label"]:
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
    out = []
    for f in files:
        ext = os.path.splitext(f.filename)[1].lower()
        if ext not in IMG_EXT:
            continue
        tmp = os.path.join(STORAGE, "_upload_" + os.path.basename(f.filename))
        f.save(tmp)
        try:
            out.append(public(ingest(tmp, request.form.get("sample_id", ""))))
        finally:
            os.remove(tmp)
    return jsonify(out)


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
                         auto_match="", final_label="retake", reviewed_at=now(), status="retake")
        return jsonify(public(r))
    r = store.update(scan_id, operator=d.get("operator", ""), human_detected=detected,
                     human_label=label, human_other_text=d.get("other_text", ""),
                     human_at=now(), human_seconds=d.get("seconds", ""),
                     auto_match="yes" if label == r["ai_label"] else "no",
                     status="answered")
    return jsonify(public(r))


@app.post("/api/scan/<scan_id>/verdict")
def verdict(scan_id):
    r = store.get(scan_id)
    if not r or not r["human_label"]:
        abort(400)
    d = request.get_json(force=True)
    r = store.update(scan_id, verdict=d.get("verdict", ""),
                     final_label=d.get("final_label") or r["human_label"],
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


@app.get("/api/export.csv")
def export():
    return send_file(store.path, as_attachment=True,
                     download_name=f"second_look_{time.strftime('%Y%m%d_%H%M')}.csv")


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
