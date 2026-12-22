"""
Camera taken by the station itself (OpenCV) - the fallback when the app window cannot open the
camera on its own (the page normally uses the window's camera, which knows the cameras' names).

One camera is open at a time; a reader thread keeps the latest frame. The camera is released a few
seconds after nobody asks for frames (dialog closed).
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

SHEET_SIZE = (1800, 1350)          # what the sheet photos (and the model) use: 4:3
IDLE_CLOSE = 8.0                   # seconds without a viewer -> release the camera

_lock = threading.Lock()
_cam = None                        # the open _Camera, or None


def _backend():
    if sys.platform == "darwin":
        return cv2.CAP_AVFOUNDATION
    if sys.platform.startswith("win"):
        return cv2.CAP_DSHOW
    return cv2.CAP_ANY


class _Camera:
    def __init__(self, index: int):
        self.index = index
        self.cap = cv2.VideoCapture(index, _backend())
        if not self.cap.isOpened():
            raise RuntimeError(f"camera {index + 1} cannot be opened")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)       # the Logitech C920 gives 1920 x 1080
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        self.frame = None
        self.used = time.time()
        self.alive = True
        threading.Thread(target=self._read, daemon=True).start()
        t0 = time.time()
        while self.frame is None and time.time() - t0 < 5:     # first frame (the camera wakes up)
            time.sleep(0.05)
        if self.frame is None:
            self.close()
            raise RuntimeError(f"camera {index + 1} gives no picture")

    def _read(self):
        while self.alive:
            ok, f = self.cap.read()
            if ok:
                self.frame = f
            else:
                time.sleep(0.05)
            if time.time() - self.used > IDLE_CLOSE:
                self.close()

    def close(self):
        global _cam
        self.alive = False
        try:
            self.cap.release()
        except Exception:
            pass
        with _lock:
            if _cam is self:
                _cam = None


def get(index: int) -> _Camera:
    """The open camera `index` (opens it, closing another one first)."""
    global _cam
    with _lock:
        cam = _cam
    if cam is not None and cam.alive and cam.index == index:
        cam.used = time.time()
        return cam
    if cam is not None:
        cam.close()
    cam = _Camera(index)
    with _lock:
        _cam = cam
    return cam


def _mac_names() -> list[str]:
    try:
        out = subprocess.run(["system_profiler", "SPCameraDataType", "-json"],
                             capture_output=True, text=True, timeout=6).stdout
        return [c.get("_name", "") for c in json.loads(out).get("SPCameraDataType", [])]
    except Exception:
        return []


def list_cameras(max_index: int = 4) -> list[dict]:
    """Cameras that give a picture: [{index, name}]. On a Mac the names come from the system;
    their order is usually the camera numbers' order, so they are shown as a hint only."""
    names = _mac_names() if sys.platform == "darwin" else []
    found = []
    with _lock:
        busy = _cam.index if _cam is not None and _cam.alive else None
    for i in range(max_index):
        if i == busy:
            found.append(i)
            continue
        cap = cv2.VideoCapture(i, _backend())
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        if ok:
            found.append(i)
    same = len(names) == len(found)
    return [{"index": i, "name": (f"Camera {k + 1}" + (f" – {names[k]}" if same and names[k] else ""))}
            for k, i in enumerate(found)]


def preferred(cams: list[dict]) -> int | None:
    """The Logitech (C920) if it is listed, else the first camera."""
    for c in cams:
        if "c920" in c["name"].lower() or "logitech" in c["name"].lower():
            return c["index"]
    return cams[0]["index"] if cams else None


def to_sheet(frame: np.ndarray) -> np.ndarray:
    """Centre 4:3 part of the camera picture at the sheet-photo size (1800 x 1350) -
    exactly the area the guide frame in the camera window shows."""
    h, w = frame.shape[:2]
    if w / h > 4 / 3:
        cw = int(round(h * 4 / 3)); x = (w - cw) // 2
        frame = frame[:, x:x + cw]
    else:
        ch = int(round(w * 3 / 4)); y = (h - ch) // 2
        frame = frame[y:y + ch]
    return cv2.resize(frame, SHEET_SIZE, interpolation=cv2.INTER_AREA)


def jpeg(img: np.ndarray, width: int | None = None, quality: int = 90) -> bytes:
    if width and img.shape[1] > width:
        img = cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def mjpeg(index: int, width: int = 960, fps: float = 10.0):
    """Live picture for an <img> tag (multipart JPEG), 4:3 like the sheet photos."""
    while True:
        try:
            cam = get(index)
        except RuntimeError:
            return
        f = cam.frame
        if f is not None:
            b = jpeg(to_sheet(f), width, 75)
            yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(b)).encode() + b"\r\n\r\n" + b + b"\r\n"
        time.sleep(1 / fps)
