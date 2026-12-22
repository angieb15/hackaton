"""Held-out degradations for robustness testing.

These are deliberately implemented differently from (or go beyond) the training
augmentation, so they measure generalisation rather than memorised jitter.
All take and return uint8 RGB crops (H, W, 3) and leave the diagnosis unchanged.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np


def _u8(x):
    return np.clip(x, 0, 255).astype(np.uint8)


def jpeg(x, r, q=12):
    return cv2.imdecode(cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)


def low_res(x, r, f=0.33):
    h, w = x.shape[:2]
    return cv2.resize(cv2.resize(x, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)


def motion_blur(x, r, n=9):
    k = np.zeros((n, n), np.float32); k[:, n // 2] = 1 / n      # vertical: worst case for bands
    return cv2.filter2D(x, -1, k, borderType=cv2.BORDER_REPLICATE)


def sensor_noise(x, r, s=22):
    n = r.normal(0, s, x.shape).astype(np.float32)
    return _u8(x + cv2.GaussianBlur(n, (3, 3), 0) * 1.5)       # spatially correlated


def faded(x, r, k=0.4):
    bg = np.quantile(x.reshape(-1, 3), .8, axis=0)
    return _u8(bg * np.clip(x / bg, .01, 1.2) ** k)


def overstained(x, r, k=2.5):
    return faded(x, r, k)


def smile(x, r, a=7):
    """Curved migration front across the lanes."""
    h, w = x.shape[:2]
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    dy = a * ((xx / w * 2 - 1) ** 2 - .5) * r.choice([-1, 1])
    return cv2.remap(x, xx, (yy - dy).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def tilt(x, r, deg=3.0):
    h, w = x.shape[:2]                                          # x is stored at half scale
    s = np.tan(np.radians(deg)) * 2 * r.choice([-1, 1])
    return cv2.warpAffine(x, np.float32([[1, 0, 0], [s, 1, -s * w / 2]]), (w, h), borderMode=cv2.BORDER_REPLICATE)


def other_stain(x, r):
    """Violet -> red-brown (e.g. acid violet vs. Ponceau/amido-black-like)."""
    return _u8(x[..., [2, 1, 0]] * np.array([1.0, .95, .9]))


def shadow(x, r):
    h, w = x.shape[:2]
    c = r.uniform(.2, .8) * w
    return _u8(x * (1 - .5 / (1 + np.exp(-(np.arange(w) - c) / 4)))[None, :, None])


def misplaced(x, r):
    return cv2.warpAffine(x, np.float32([[1, 0, r.choice([-6, 6])], [0, 1, r.choice([-10, 10])]]), (x.shape[1], x.shape[0]), borderMode=cv2.BORDER_REPLICATE)


SUITE = {"clean": lambda x, r: x, "jpeg q12": jpeg, "low resolution": low_res, "vertical motion blur": motion_blur,
         "correlated noise": sensor_noise, "faded stain": faded, "overstained": overstained, "smile": smile,
         "tilt 3°": tilt, "other stain colour": other_stain, "hard shadow": shadow, "misplaced crop": misplaced}


def apply(name: str, crops: np.ndarray, seed=0) -> np.ndarray:
    fn = SUITE[name]
    with ThreadPoolExecutor(4) as ex:
        return np.stack(list(ex.map(lambda i: fn(crops[i], np.random.default_rng(seed + i)), range(len(crops)))))
