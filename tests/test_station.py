"""The station with the real networks, through its own web API.

python -m pytest tests                       # logic only
IFE_DATA=/path/to/IFE/data python -m pytest tests    # + real sheet photos (raw/ and processed/manifest.csv)

Everything is written to a temporary folder (SECOND_LOOK_HOME), never to the station's own records.
"""
import csv, functools, io, json, os, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
HOME = Path(tempfile.mkdtemp(prefix="second_look_test_"))
os.environ["SECOND_LOOK_HOME"] = str(HOME)
# a station that was used with the previous engine: its registry must be carried over
(HOME / "models").mkdir()
(HOME / "models/registry.json").write_text(json.dumps({"active": "v1", "threshold": 150, "versions": [
    {"version": "base", "file": None, "status": "retired", "created_at": "x", "trigger": "Original model shipped with the app"},
    {"version": "v1", "file": "v1.joblib", "status": "active", "created_at": "x", "trigger": "Manual", "lab_ids": ["a"]}]}))

import cv2
import numpy as np
import pytest

import app as station
import model as engine
import retrain
import sheet
from ife import gels, geometry as geo
from ife.labels import PATTERNS, parse_answer
from ife.paths import DATA
from store import ab_text, canonical, join_abs, split_abs

photos = pytest.mark.skipif(not (DATA / "processed/manifest.csv").exists(), reason="set IFE_DATA to test on sheet photos")


def gel(want=lambda answers: True, skip=0):
    """(jpg path, {sample: set of (heavy, light)}) of a photo in the locked test part."""
    by = {}
    for r in csv.DictReader(open(DATA / "processed/manifest.csv", encoding="utf-8")):
        if r["fold"] == "-1":
            by.setdefault(r["path"], {})[int(r["sample"])] = {engine.ANTIBODIES[PATTERNS.index(p)] for p in parse_answer(r["answer"])}
    return [(DATA / "raw" / p, t) for p, t in sorted(by.items()) if want(t)][skip]


@pytest.fixture(scope="module")
def web():
    c = station.app.test_client()
    assert c.get("/api/queue").status_code == 401                       # signed out: nothing is served
    r = c.post("/api/auth/register", json=dict(name="Test Reader", username="tester", password=os.urandom(8).hex()))
    assert r.status_code == 200
    return c


def upload(web, img, name):
    raw = img if isinstance(img, bytes) else cv2.imencode(".jpg", img)[1].tobytes()
    r = web.post("/api/upload", data=dict(file=(io.BytesIO(raw), name), mode="sheet"))
    assert r.status_code == 200, r.get_data(as_text=True)
    return r.get_json()


def marked(web, sheet_id):
    """Pixels in the colour of the computer's marks on the picture of the whole sheet."""
    r = web.get(f"/sheets/{sheet_id}/preview.png")
    assert r.status_code == 200 and r.mimetype == "image/png"
    return int((cv2.imdecode(np.frombuffer(r.data, np.uint8), 1) == engine.MARK).all(-1).sum())


def read(web, scan_id, abs_):
    body = dict(v="pos" if abs_ else "neg", antibodies=[dict(h=h, l=l) for h, l in abs_], seconds=3)
    r = web.post(f"/api/scan/{scan_id}/human", json=body)
    assert r.status_code == 200, r.get_data(as_text=True)
    return r.get_json()


def confirm(web, scan_id, verdict="correct"):
    """The reader judges the computer's answer - required before another sample can be read."""
    r = web.post(f"/api/scan/{scan_id}/verdict", json=dict(verdict=verdict))
    assert r.status_code == 200 and r.get_json()["status"] == "done"


# ------------------------------------------------------------------ logic
def test_antibody_lists_survive_the_file():
    a = [("-", "L"), ("G", "K"), ("M", "-")]
    assert set(split_abs(join_abs(a))) == set(a) and split_abs("") == []
    assert canonical(a) == [("G", "K"), ("M", "-"), ("-", "L")]
    assert [ab_text(*x) for x in engine.ANTIBODIES][-2:] == ["κ only", "λ only"]


def test_several_antibodies_agree_only_when_all_are_the_same():
    r = dict(ai_label="biclonal", ai_antibodies="G-K;A-L")
    assert station.same_answer("biclonal", [("A", "L"), ("G", "K")], r) == "yes"
    assert station.same_answer("biclonal", [("A", "L"), ("G", "L")], r) == "no"
    assert station.same_answer("biclonal", [("A", "L"), ("G", "L")], dict(ai_label="biclonal", ai_antibodies="")) == "yes"   # earlier engine
    assert station.same_answer("G-K", [("G", "K")], dict(ai_label="G-K", ai_antibodies="G-K")) == "yes"


def test_only_answers_the_model_can_express_are_learned():
    f = lambda **k: retrain.final_antibodies(k)
    assert f(final_label="negative") == [] and f(final_label="free-L") == [("-", "L")]
    assert f(final_label="biclonal", final_antibodies="G-K;--L") == [("G", "K"), ("-", "L")]
    assert f(final_label="biclonal", final_antibodies="") is None and f(final_label="G-none") is None and f(final_label="review") is None
    assert f(final_label="biclonal", final_antibodies="G-K;M--") is None


def test_a_band_is_reported_from_070_but_ruled_out_only_up_to_025():
    """The two sides are not alike: wrongly denying a band is the dangerous mistake."""
    def answer(score):
        members = np.full((5, 1, 8), .02); members[..., 0] = score          # IgG κ gets this score, the rest are clearly absent
        p = members.mean(0)[0]
        gm = object.__new__(engine.GelModel); gm.refer_below = engine.CFG["refer_below"]
        return gm._reading(members[:, 0], p, np.full(8, 200.), float(engine.confidence(members)[0]), "gel", True, True)
    for score, label in ((.95, "G-K"), (.72, "G-K"), (.68, "review"), (.50, "review"), (.28, "review"), (.24, "negative")):
        r = answer(score)
        assert r.label == label and (r.confidence >= .5) == (label != "review"), score
        assert ("from 0.70 and ruled out only up to 0.25" in " ".join(r.reasons)) == (label == "review")
    shown = [answer(s).confidence for s in (.5, .6, .69, .71, .8, .99)]
    assert shown == sorted(shown)                                            # a higher score never looks less sure


def test_registry_of_the_previous_engine_is_carried_over():
    reg = station.models.reg
    assert reg["active"] == engine.SHIPPED and reg["threshold"] == 150
    assert {v["version"]: v["status"] for v in reg["versions"]} == {"base": "superseded", "v1": "superseded", engine.SHIPPED: "active"}
    with pytest.raises(ValueError):
        station.models.approve("v1", "x")
    assert station.models.get("v1") is None and station.models.model is not None


def test_unrelated_and_blank_pictures_get_no_answer():
    r = np.random.default_rng(0)
    for im in (np.full((300, 400, 3), 255, np.uint8), r.integers(0, 255, (300, 400, 3), np.uint8)):
        x = station.models.model.read([engine.crop_single(im)], "strip")[0]
        assert x.label == "review" and x.why_unsure == "not an IFE sample" and x.confidence == 0 and not x.antibodies and x.band is None


# ------------------------------------------------------------------ the whole flow on sheet photos
@photos
def test_blind_reading_then_comparison_and_evidence(web):
    path, truth = gel(lambda t: any(len(a) > 1 for a in t.values()) and any(not a for a in t.values()))
    rows = upload(web, path.read_bytes(), "Meir run 14.jpg")
    assert [int(r["sheet_position"]) for r in rows] == list(range(1, 10)) and rows[0]["sheet_id"] == "Meir_run_14"
    for r in rows:                                                       # nothing about the answer before the reading
        assert not [k for k in r if k.startswith("ai_") or k in ("computer_result", "has_evidence", "shared")]
        assert web.get(f"/api/scan/{r['scan_id']}/evidence").status_code == 403
        assert web.get(f"/annotated/{r['scan_id']}.png").status_code == 403
    assert marked(web, "Meir_run_14") == 0
    assert "Hidden until read" in web.get("/api/export.csv").get_data(as_text=True)
    for r in rows:
        want = truth[int(r["sheet_position"])]
        s = read(web, r["scan_id"], canonical(want))
        assert set(split_abs(s["ai_antibodies"])) == want, (s["sheet_position"], s["computer_result"], want)
        if s["ai_label"] != "review":
            assert s["auto_match"] == "yes" and s["computer_result"] == s["human_result"]
        e = web.get(f"/api/scan/{r['scan_id']}/evidence").get_json()
        assert {engine.ANTIBODIES[k] for k, v in enumerate(e["scores"]) if v >= e["cut"]} == want
        assert {k: round(v, 3) for k, v in zip(e["keys"], e["scores"])} == {k: round(v, 3) for k, v in json.loads(s["ai_scores"]).items()}
        for a in want:                                                   # taking the band away takes the score away
            k = engine.ANTIBODIES.index(a); loss = np.array(e["maps"][str(k)]["loss"])
            lanes = [j for j, c in enumerate(e["cols"]) if c[2] in e["expected"][k]]
            assert loss[:, lanes].max() > .5 and loss[:, lanes].max() == loss.max()
        v = web.post(f"/api/scan/{r['scan_id']}/verdict", json=dict(verdict="correct", final_label="ab:" + s["ai_antibodies"] if len(want) > 1 else s["ai_label"])).get_json()
        assert v["status"] == "done" and (len(want) < 2 or set(split_abs(v["final_antibodies"])) == want)
    assert marked(web, "Meir_run_14") > 500                               # marks appear once read
    assert web.get("/api/stats").get_json()["match_rate"] is not None
    row = next(r for r in station.store.all() if r["ai_label"] == "biclonal")
    assert " + " in row["final_result"] and row["final_result"] in web.get("/api/export.csv").get_data(as_text=True)


@photos
@pytest.mark.parametrize("turns", [1, 2, 3])
def test_sheet_in_any_orientation_is_turned_upright(web, turns):
    path, truth = gel(skip=3)
    rows = upload(web, np.ascontiguousarray(np.rot90(cv2.imread(str(path)), turns)), f"turned{'abc'[turns - 1]}.jpg")
    got = {int(r["sheet_position"]): set(split_abs(station.store.get(r["scan_id"])["ai_antibodies"])) for r in rows}
    assert got == truth
    saved = cv2.imread(str(HOME / "storage/sheets" / (rows[0]["sheet_id"] + ".png")))
    assert saved.shape == cv2.imread(str(path)).shape


@photos
def test_marks_sit_on_dark_bands_of_the_picture_on_screen(web):
    path, truth = gel(skip=5)
    for r in upload(web, path.read_bytes(), "marks.jpg"):
        row = station.store.get(r["scan_id"]); b = json.loads(row["ai_band"])
        im = cv2.imread(str(HOME / "storage/images" / row["image_file"])).astype(float)[..., 1]
        h, w = im.shape
        for m in ([b] + b.get("more", [])) if b else []:
            y0, y1, x0, x1 = int(m["y0"] * h), int(m["y1"] * h), int(m["x0"] * w) + 8, int(m["x1"] * w) - 8
            band = im[y0:y1, x0:x1].mean(1)
            around = np.r_[im[max(y0 - 8, 0):y0 - 3, x0:x1].mean(1), im[y1 + 3:y1 + 8, x0:x1].mean(1)]
            assert band.min() < around.mean() - 3


def page_without_print(photo, size, gap, tilt=0., empty=()):
    """The nine samples of a photo laid on a blank page: other size and spacing, and not one printed mark, letter or number."""
    up, H, _ = engine.find_gel(photo)
    (W, HH), (gx, gy) = size, gap
    k = min(W * .9 / (3 + 2 * gx) / geo.CELL_W, HH * .9 / (3 + 2 * gy) / geo.CELL_H)
    page, x0, y0 = np.full((HH, W, 3), 255, np.uint8), W * .05, HH * .05
    for n in range(1, 10):
        q = cv2.perspectiveTransform(geo.cell_quad(n)[None], geo.of_sample(H, n))[0]
        flat = np.float32([[0, 0], [geo.CELL_W, 0], [geo.CELL_W, geo.CELL_H], [0, geo.CELL_H]])
        cell = cv2.warpPerspective(up, cv2.getPerspectiveTransform(np.float32(q), flat), (geo.CELL_W, geo.CELL_H), flags=cv2.INTER_AREA)
        paper = np.percentile(cell.reshape(-1, 3), 90, axis=0)
        cell = np.clip(cell / paper * 255, 0, 255).astype(np.uint8)
        cell[gels.stain(cell[..., ::-1].copy()) == 0] = 255
        c, r = (n - 1) % 3, 2 - (n - 1) // 3
        x, y = int(x0 + c * (1 + gx) * k * geo.CELL_W), int(y0 + r * (1 + gy) * k * geo.CELL_H)
        small = cv2.resize(cell, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        if n not in empty:
            page[y:y + small.shape[0], x:x + small.shape[1]] = small
    M = cv2.getRotationMatrix2D((W / 2, HH / 2), tilt, 1)
    return cv2.warpAffine(page, M, (W, HH), borderValue=(255,) * 3)


@photos
@pytest.mark.parametrize("size, gap, tilt, empty", [((2040, 1660), (.0, .30), 0, ()), ((1020, 830), (.12, .10), 3, ()),
                                                    ((1600, 1000), (.05, .02), -4, ()), ((2040, 1660), (.05, .30), 0, (5,))])
def test_samples_are_found_by_the_gels_whatever_the_page(size, gap, tilt, empty):
    path, truth = gel()
    page = page_without_print(cv2.imread(str(path)), size, gap, tilt, empty)
    assert engine._marks_at(page[..., ::-1].copy()) is None                 # nothing printed to hold on to
    layout, _, cells = sheet.cut(page)
    assert layout == "if9" and [c["position"] for c in cells] == list(range(1, 10)) and all(c["reliable"] for c in cells)
    answers = engine.GelModel.load().read([c["crop"] for c in cells], "gel", True)
    for c, a in zip(cells, answers):
        if c["position"] not in empty:
            assert {tuple(x) for x in a.antibodies} == truth[c["position"]], c["position"]


@photos
@pytest.mark.parametrize("empty", [(1, 2, 3), (7, 8, 9), (3, 6, 9)])
def test_a_sheet_that_could_be_numbered_two_ways_is_never_trusted(empty):
    layout, _, cells = sheet.cut(page_without_print(cv2.imread(str(gel()[0])), (2040, 1660), (.05, .30), 0, empty))
    assert layout != "if9" or not any(c["reliable"] for c in cells)


@photos
def from_the_camera(sheet_img, table, fill, tilt):
    """What a fixed 1920 x 1080 camera sees: the sheet somewhere on a table, slightly turned, dimmer on one side, with noise."""
    (h, w), (W, H) = sheet_img.shape[:2], (1920, 1080)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), tilt, fill * min(W / w, H / h))
    M[:, 2] += [W / 2 - w / 2 + 60 * (1 - fill), H / 2 - h / 2]
    on = cv2.warpAffine(np.ones((h, w), np.float32), M, (W, H), flags=cv2.INTER_AREA)[..., None]
    photo = np.float32(table) * (1 - on) + cv2.warpAffine(sheet_img, M, (W, H), flags=cv2.INTER_AREA) * on
    photo = photo * np.linspace(1, .8, W)[None, :, None] + np.random.default_rng(0).normal(0, 2, (H, W, 3))
    return np.clip(photo, 0, 255).astype(np.uint8)


def shoot(web, img, name=""):
    return web.post("/api/capture", data=dict(photo=(io.BytesIO(cv2.imencode(".png", img)[1].tobytes()), "photo.png"), name=name))


@photos
@pytest.mark.parametrize("table, fill, tilt, turns, name", [((40, 42, 45), .9, 4, 0, "Meir 14"), ((140, 85, 60), .7, -3, 0, "20261222"),
                                                            ((228, 228, 224), .62, 2, 0, ""), ((140, 85, 60), .8, 0, 2, "")])
def test_a_camera_photo_is_cut_by_its_gels_and_can_teach(web, table, fill, tilt, turns, name):
    path, truth = gel(skip=3)
    photo = from_the_camera(np.ascontiguousarray(np.rot90(cv2.imread(str(path)), turns)), table, fill, tilt)
    r = shoot(web, photo, name); d = r.get_json()
    assert r.status_code == 200 and d["sure"] and len(d["samples"]) == 9
    assert d["sheet_id"].startswith(name.replace(" ", "_") or "Sheet-")
    assert all("ai_label" not in s and "computer_result" not in s for s in d["samples"])                # still a blind reading
    rows = {int(s["sheet_position"]): station.store.get(s["scan_id"]) for s in d["samples"]}
    for n, row in rows.items():
        assert row["source"] == "camera"
        assert row["ai_label"] == "review" or set(split_abs(row["ai_antibodies"])) == truth[n], n
    assert sum(row["ai_label"] != "review" for row in rows.values()) >= 7
    # the photo is kept exactly as taken, and a sample with a final diagnosis joins the training material
    assert np.array_equal(cv2.imread(str(HOME / "storage/originals" / (d["sheet_id"] + ".png"))), photo)
    sid = rows[1]["scan_id"]
    before = len(retrain.verified(station.store.all()))
    read(web, sid, sorted(truth[1]))
    assert web.post(f"/api/scan/{sid}/verdict", json=dict(verdict="correct")).status_code == 200
    assert len(retrain.verified(station.store.all())) == before + 1 and station.load_crop(station.store.get(sid)) is not None


def test_a_camera_photo_without_gels_is_not_queued_but_kept(web):
    n, kept = len(station.store.all()), HOME / "storage/photos_not_read"
    table = np.full((1080, 1920, 3), (140, 85, 60), np.uint8); before = len(list(kept.glob("*.png")))
    r = shoot(web, table)
    assert r.status_code == 422 and "not found" in r.get_json()["error"]
    assert web.post("/api/capture", data=dict(photo=(io.BytesIO(b"no picture"), "photo.png"))).status_code == 400
    assert len(station.store.all()) == n and len(list(kept.glob("*.png"))) == before + 1


def test_correcting_partly_right_and_final_choice(web):
    path, truth = gel(lambda t: any(len(a) == 2 for a in t.values()), skip=1)
    r = next(x for x in upload(web, path.read_bytes(), "partly.jpg") if len(truth[int(x["sheet_position"])]) == 2)
    a, b = canonical(truth[int(r["sheet_position"])])
    s = read(web, r["scan_id"], [a])
    assert s["auto_match"] == "no" and s["shared"] == [ab_text(*a)]
    bad = web.post(f"/api/scan/{r['scan_id']}/verdict", json=dict(verdict="incorrect", final_label="ab:M-K;M-L"))
    assert bad.status_code == 400 or {a, b} == {("M", "K"), ("M", "L")}
    s = web.post(f"/api/scan/{r['scan_id']}/edit-human", json=dict(v="pos", antibodies=[dict(h=x[0], l=x[1]) for x in (b, a)])).get_json()
    assert s["auto_match"] == "yes" and s["human_edited"] == "yes" and [tuple(x) for x in s["antibodies"]] == [b, a]
    confirm(web, r["scan_id"])


@photos
def test_the_computers_answer_must_be_confirmed_before_the_next_sample(web):
    path, truth = gel(skip=4)
    rows = upload(web, path.read_bytes(), "confirm.jpg")
    one, two = (r["scan_id"] for r in rows[:2])
    body = dict(v="neg", antibodies=[], seconds=3)
    assert "confirm_first" not in web.get(f"/api/scan/{two}").get_json()
    read(web, one, canonical(truth[1]))
    r = web.post(f"/api/scan/{two}/human", json=body)                     # also when the page is bypassed
    assert r.status_code == 409 and r.get_json()["confirm_first"] == one and "confirm" in r.get_json()["error"]
    assert station.store.get(two)["status"] == "pending"
    d = web.get(f"/api/scan/{two}").get_json()
    assert d["confirm_first"] == one and not any(k.startswith("ai_") for k in d)                      # still blind
    assert web.get("/api/queue").get_json()["confirm_first"] == one
    assert web.post(f"/api/scan/{one}/verdict", json={}).status_code == 400                           # no empty confirmation
    confirm(web, one, "incorrect")
    assert web.get("/api/queue").get_json()["confirm_first"] == ""
    read(web, two, canonical(truth[2]))
    confirm(web, two)


@photos
def test_the_report_is_an_excel_file_like_the_labs_document(web):
    openpyxl = pytest.importorskip("openpyxl")
    path, truth = gel(skip=5)
    rows = upload(web, path.read_bytes(), "excel.jpg")
    read(web, rows[0]["scan_id"], canonical(truth[1]))
    assert web.post(f"/api/scan/{rows[0]['scan_id']}/verdict", json=dict(verdict="correct", notes="=1+1")).status_code == 200
    r = web.get("/api/export.xlsx")
    assert r.status_code == 200 and "spreadsheetml" in r.mimetype and ".xlsx" in r.headers["Content-Disposition"]
    ws = openpyxl.load_workbook(io.BytesIO(r.data)).active
    assert ws["C1"].value == "Second Look" and ws["J1"].value.startswith("Exported ") and ws["J2"].value == "by Test Reader"
    assert [ws.cell(6, c).value for c in (2, 4, 6, 8)] == ["Samples", "Read", "Reader ↔ computer agreement", "Computer correct"]
    assert [c.value for c in ws[9]][1:] == station.REPORT_COLUMNS and len(ws._images) == 1
    table = {(x[1], x[2]): x[1:] for x in ws.iter_rows(min_row=10, values_only=True) if x[2]}
    done, unread = table[("excel", "1/9")], table[("excel", "2/9")]
    assert done[6] == "✓ Correct" and done[7] == station.store.get(rows[0]["scan_id"])["final_result"] and done[8] == "=1+1"
    assert unread[4:6] == ("Not read yet", "Hidden until read") and unread[6] in ("", None)            # blinding holds in the file
    assert ws["J10"].data_type != "f" and all(c.data_type != "f" for row in ws.iter_rows() for c in row)


@photos
def test_recut_keeps_the_sheet_when_it_fails_and_delete_leaves_nothing(web):
    path, _ = gel(skip=6)
    rows = upload(web, path.read_bytes(), "recut.jpg"); sid = rows[0]["sheet_id"]
    new = web.post(f"/api/sheet/{sid}/resplit", json=dict(layout="1x1")).get_json()["samples"]
    assert len(new) == 1
    assert len(web.post(f"/api/sheet/{sid}/resplit", json=dict(layout="if9")).get_json()["samples"]) == 9
    blank = upload(web, np.full((900, 1200, 3), 250, np.uint8), "blank.jpg")
    assert {station.store.get(r["scan_id"])["ai_unsure"] for r in blank} == {"not an IFE sample"}
    r = web.post(f"/api/sheet/{blank[0]['sheet_id']}/resplit", json=dict(layout="if9"))
    assert r.status_code == 409 and len(web.get(f"/api/sheet/{blank[0]['sheet_id']}").get_json()["samples"]) == len(blank)
    while station._evidence_jobs.qsize():
        time.sleep(.2)
    assert web.post("/api/data/delete-all", json=dict(confirm="DELETE")).status_code == 200
    time.sleep(3)
    left = [p.name for d in ("images", "crops", "evidence", "annotated", "sheets", "originals") for p in (HOME / "storage" / d).iterdir()]
    assert left == [] and station.store.all() == []


@photos
def test_sheets_scanned_before_this_model_can_still_teach_it(web):
    path, truth = gel(skip=8)
    rows = upload(web, path.read_bytes(), "old.jpg")
    for r in rows:
        os.remove(station._crop_file(r["scan_id"]))
        station.store.update(r["scan_id"], ai_model_version="base")
    r = station.store.get(rows[4]["scan_id"])
    assert station.load_crop(r).shape == (258, 226, 3)
    assert station.evidence_for(r) is None                               # but no evidence for an answer another engine gave


@photos
def test_joined_pictures_of_single_samples_are_cut_where_the_networks_expect_them(web):
    X = np.load(DATA / "processed/strips.npy", mmap_mode="r")
    rows = [(i, r) for i, r in enumerate(csv.DictReader(open(DATA / "processed/strips.csv", encoding="utf-8"))) if r["fold"] == "-1"]
    pick = [rows[i] for i in np.random.default_rng(4).choice(len(rows), 9, replace=False)]
    s, p = 128, 24
    page = np.full((3 * s + 4 * p, 3 * s + 4 * p, 3), 255, np.uint8)
    for k, (i, _) in enumerate(pick):
        y, x = (p + a * (s + p) for a in divmod(k, 3))
        page[y:y + s, x:x + s] = X[i][..., ::-1]
    layout, _, cells = sheet.cut(page)
    got = station.models.model.read([c["crop"] for c in cells], "strip")
    done = upload(web, page, "joined.jpg")
    for r in done:
        read(web, r["scan_id"], [("G", "K")])
        confirm(web, r["scan_id"], "inconclusive")
    assert marked(web, done[0]["sheet_id"]) > 100 and len(done) == 9
    single = upload(web, X[pick[0][0]][..., ::-1], "one sample.png")
    assert len(single) == 1
    q = web.get("/api/queue").get_json()["pending"]
    assert next(x for x in q if x["scan_id"] == single[0]["scan_id"])["sheet_size"] == 1
    assert layout == "3x3" and sum(r.why_unsure == "not an IFE sample" for r in got) <= 1
    for r, (_, t) in zip(got, pick):
        assert r.label == "review" or set(r.antibodies) == {engine.ANTIBODIES[PATTERNS.index(a)] for a in parse_answer(t["answer"])}


@photos
def test_learning_loop_candidate_approval_and_rollback(web, monkeypatch):
    """The whole cycle; only the number of training steps is cut down."""
    monkeypatch.setattr(retrain, "finetune", functools.partial(retrain.finetune, steps=2))
    for n in range(3):
        path, truth = gel(skip=10 + n)
        for r in upload(web, path.read_bytes(), f"learn{n}.jpg"):
            want = canonical(truth[int(r["sheet_position"])])
            read(web, r["scan_id"], want)
            final = "ab:" + join_abs(want) if len(want) > 1 else engine.label_of(want)
            assert web.post(f"/api/scan/{r['scan_id']}/verdict", json=dict(verdict="correct", final_label=final)).status_code == 200
    m, shipped = station.models, station.models.model
    c = m.counts()
    assert c["train"] >= 20 and c["train"] + c["gold"] == c["verified"]
    assert web.post("/api/model/train", json=dict(name="Test Reader")).get_json()["started"]
    while m.state["running"]:
        time.sleep(.2)
    assert not m.state["error"], m.state["error"]
    v = web.get("/api/model/status").get_json()["candidate"]
    assert v["n_lab"] == c["train"] and v["compared_with"] == engine.SHIPPED and m.model is shipped           # not in use yet
    assert not {r["scan_id"] for r in station.store.all() if retrain.is_gold(r["scan_id"])} & set(m._version(v["version"])["lab_ids"])
    assert web.post("/api/model/approve", json=dict(version=v["version"], name="Lab Manager")).status_code == 200
    row = station.store.get(upload(web, gel(skip=14)[0].read_bytes(), "after.jpg")[0]["scan_id"])
    assert m.active == row["ai_model_version"] == v["version"] and m.model is not shipped
    e = station.evidence_for(row)                                        # evidence from the adapted networks
    assert {k: round(x, 3) for k, x in zip(e["keys"], e["scores"])} == {k: round(x, 3) for k, x in json.loads(row["ai_scores"]).items()}
    assert web.post("/api/model/approve", json=dict(version=engine.SHIPPED, name="Lab Manager")).status_code == 200
    assert m.active == engine.SHIPPED and m.get(v["version"]) is not None                                     # its evidence stays available


@photos
def test_unread_samples_of_an_earlier_engine_are_read_again(web):
    path, truth = gel(skip=16)
    rows = upload(web, path.read_bytes(), "carried over.jpg")
    first, others = rows[0], rows[1:]
    read(web, first["scan_id"], canonical(truth[1]))
    for r in rows:                                                       # as an earlier engine would have left them
        station.store.update(r["scan_id"], ai_model_version="base", ai_antibodies="", ai_label="review", ai_confidence=.1)
    kept = dict(station.store.get(first["scan_id"]))
    station.reread_unread()
    assert station.store.get(first["scan_id"]) == kept                   # already compared: not touched
    for r in others:
        x = station.store.get(r["scan_id"])
        assert x["ai_model_version"] == engine.SHIPPED and x["status"] == "pending"
        assert set(split_abs(x["ai_antibodies"])) == truth[int(x["sheet_position"])]
    assert not any(k.startswith("ai_") for k in web.get(f"/api/scan/{others[0]['scan_id']}").get_json())
