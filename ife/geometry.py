"""Gel geometry. One homography maps a canonical 3x3 grid to the photo."""
from __future__ import annotations
import cv2
import numpy as np

CELL_W, CELL_H = 420, 226          # one sample, in canonical (~photo) pixels
STEP_X, STEP_Y = 410, 256          # spacing between neighbouring samples
GRID = np.float32([[0, 0], [2 * STEP_X + CELL_W, 0],
                   [2 * STEP_X + CELL_W, 2 * STEP_Y + CELL_H], [0, 2 * STEP_Y + CELL_H]])
MARGIN = 16                        # context kept around a crop for jitter
X_SCALE = 0.5                      # bands are uniform along x: halve width only
CROP_H = CELL_H + 2 * MARGIN       # 258
CROP_W = int((CELL_W + 2 * MARGIN) * X_SCALE)  # 226
LANE_X = np.array([.100, .262, .422, .582, .750, .905])  # lane centres / CELL_W
# band_top (CSV units) -> canonical y. Fitted on the data, median error < 1 px.
BAND_A, BAND_B = 1.4125, 23.3


def parse_quad(s: str) -> np.ndarray:
    return np.float32([[float(v) for v in p.split()] for p in s.split(";")])


def cell_origin(sample: int) -> tuple[int, int]:
    """Samples 1-3 are the bottom row, 7-9 the top row."""
    n = sample - 1
    return (n % 3) * STEP_X, (2 - n // 3) * STEP_Y


def cell_quad(sample: int) -> np.ndarray:
    x, y = cell_origin(sample)
    return np.float32([[x, y], [x + CELL_W, y], [x + CELL_W, y + CELL_H], [x, y + CELL_H]])


def grid_homography(quads: dict[int, np.ndarray]) -> np.ndarray:
    """Least-squares canonical->photo homography from per-sample quads."""
    src = np.concatenate([cell_quad(s) for s in quads])
    dst = np.concatenate([quads[s] for s in quads])
    return cv2.findHomography(src, dst)[0]


def of_sample(H: np.ndarray, sample: int) -> np.ndarray:
    """H is one homography for the whole sheet (3, 3), or one for each sample (9, 3, 3)."""
    return H if H.ndim == 2 else H[sample - 1]


def rectify(photo: np.ndarray, H: np.ndarray, sample: int) -> np.ndarray:
    """Cut one sample out of the photo, returning uint8 (CROP_H, CROP_W, 3)."""
    x, y = cell_origin(sample)
    T = np.array([[1, 0, x - MARGIN], [0, 1, y - MARGIN], [0, 0, 1]], np.float64)
    size = (CELL_W + 2 * MARGIN, CROP_H)
    full = cv2.warpPerspective(photo, of_sample(H, sample) @ T, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REPLICATE)
    return cv2.resize(full, (CROP_W, CROP_H), interpolation=cv2.INTER_AREA)
