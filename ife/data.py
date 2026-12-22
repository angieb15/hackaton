"""In-memory access to rectified crops, labels and band positions."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
from . import geometry as geo
from .labels import INDEX, N_PATTERNS, PATTERNS
from .paths import PROCESSED

try:
    import pandas as pd             # training only: the station itself never needs it
except ImportError:
    pd = None

TEST_FOLD = -1


@dataclass
class Samples:
    x: torch.Tensor      # uint8 N,3,CROP_H,CROP_W
    y: torch.Tensor      # float N,8
    band: torch.Tensor   # float N,8: crop row of each pattern's band, NaN if absent
    meta: pd.DataFrame
    sigma: torch.Tensor  # float N: half-thickness of a band, in rows (localisation target)

    def __len__(self):
        return len(self.y)


def load_manifest() -> pd.DataFrame:
    return pd.read_csv(PROCESSED / "manifest.csv", keep_default_na=False,
                       na_values={"band_top": [""], "band_density": [""]})


def band_rows(d: pd.DataFrame) -> np.ndarray:
    out = np.full((len(d), N_PATTERNS), np.nan, np.float32)
    for i, (pats, tops) in enumerate(zip(d.patterns, d.band_top)):
        if pats:
            for p, t in zip(pats.split(";"), str(tops).split(";")):
                out[i, INDEX[p]] = float(t) * geo.BAND_A + geo.BAND_B + geo.MARGIN
    return out


def load_samples(mask=None, manifest=None) -> Samples:
    """`mask` is a boolean array over the manifest rows."""
    d = load_manifest() if manifest is None else manifest
    ix = np.arange(len(d)) if mask is None else np.flatnonzero(mask)
    crops = np.load(PROCESSED / "crops.npy", mmap_mode="r")
    d = d.iloc[ix]
    x = torch.from_numpy(np.ascontiguousarray(crops[ix])).permute(0, 3, 1, 2).contiguous()
    return Samples(x, torch.from_numpy(d[PATTERNS].to_numpy(np.float32)),
                   torch.from_numpy(band_rows(d)), d.reset_index(drop=True), torch.full((len(d),), 2.5))


def load_strips(mask=None, manifest=None) -> Samples:
    """Single-sample images, mapped to the canonical crop (see strips.py)."""
    from .strips import to_canonical, yy_to_crop_row
    d = load_strip_manifest() if manifest is None else manifest
    ix = np.arange(len(d)) if mask is None else np.flatnonzero(mask)
    raw = np.load(PROCESSED / "strips.npy", mmap_mode="r")
    x = np.stack([to_canonical(raw[i]) for i in ix])
    d = d.iloc[ix].reset_index(drop=True)
    y = d[PATTERNS].to_numpy(np.float32)
    row = yy_to_crop_row((d.YY1 + d.YY2) / 2).astype(np.float32)
    band = np.where(y > 0, row[:, None], np.nan).astype(np.float32)
    # one positive has no YY1/YY2: label kept, localisation target skipped (NaN band)
    return Samples(torch.from_numpy(x).permute(0, 3, 1, 2).contiguous(), torch.from_numpy(y),
                   torch.from_numpy(band), d, torch.full((len(d),), 5.0))


def load_strip_manifest() -> pd.DataFrame:
    return pd.read_csv(PROCESSED / "strips.csv")
