"""Networks.

LaneNet encodes how experts read a gel:
  1. every lane goes through the SAME small CNN, which keeps vertical position;
  2. lanes are compared row by row: a clone is a sharp band at one height in one
     heavy lane AND one light lane; a free light chain has no heavy partner;
  3. it outputs a score per pattern per row, pooled into 8 sample-level logits.
The row map doubles as an explanation (where the band is).
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import geometry as geo
from .augment import OUT_H, OUT_W
from .labels import N_PATTERNS


def normalise(x):
    return (x - 0.7) / 0.25


class Res2d(nn.Module):
    def __init__(self, a, b, stride=(1, 1)):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU(),
                                 nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b))
        self.skip = nn.Identity() if a == b and stride == (1, 1) else nn.Sequential(
            nn.AvgPool2d(stride, stride, ceil_mode=True), nn.Conv2d(a, b, 1, bias=False), nn.BatchNorm2d(b))

    def forward(self, x):
        return F.silu(self.net(x) + self.skip(x))


class Res1d(nn.Module):
    def __init__(self, c, dilation, drop):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(c, c, 5, padding=2 * dilation, dilation=dilation, bias=False),
                                 nn.BatchNorm1d(c), nn.SiLU(), nn.Dropout(drop), nn.Conv1d(c, c, 1, bias=False),
                                 nn.BatchNorm1d(c))

    def forward(self, x):
        return F.silu(x + self.net(x))


class LaneNet(nn.Module):
    LANE_W = 40

    def __init__(self, width=32, hidden=160, drop=0.1):
        super().__init__()
        off = (geo.MARGIN * geo.X_SCALE) - (geo.CROP_W - OUT_W) / 2
        starts = [int(round(c * geo.CELL_W * geo.X_SCALE + off - self.LANE_W / 2)) for c in geo.LANE_X]
        self.starts = [min(max(s, 0), OUT_W - self.LANE_W) for s in starts]
        w = width
        self.encoder = nn.Sequential(
            nn.Conv2d(3, w, (5, 3), (1, 2), (2, 1), bias=False), nn.BatchNorm2d(w), nn.SiLU(),
            Res2d(w, 2 * w, (2, 2)), Res2d(2 * w, 3 * w, (1, 2)),
            nn.Conv2d(3 * w, 3 * w, (1, 5), bias=False), nn.BatchNorm2d(3 * w), nn.SiLU())
        self.fuse = nn.Sequential(nn.Conv1d(6 * 3 * w, hidden, 1, bias=False), nn.BatchNorm1d(hidden), nn.SiLU(),
                                  nn.Dropout(drop), *[Res1d(hidden, d, drop) for d in (1, 2, 4, 8)])
        self.head = nn.Conv1d(hidden, N_PATTERNS, 1)
        nn.init.constant_(self.head.bias, -4.0)

    def lanes(self, x):
        """Images -> B, 6, 3, H, LANE_W: the six windows the network looks at."""
        x = normalise(x)
        return torch.stack([x[..., s:s + self.LANE_W] for s in self.starts], 1)

    def forward(self, x):
        lanes = self.lanes(x)
        f = self.encoder(lanes.flatten(0, 1)).squeeze(-1)         # B*6, C, rows
        return self.compare(f.reshape(len(x), 6, *f.shape[1:]))

    def compare(self, f):
        """Lane features B, 6, C, rows -> (sample logits, row logits)."""
        rows = self.head(self.fuse(f.flatten(1, 2)))              # B, 8, rows
        # smooth maximum over rows: "is there such a band anywhere?"
        return rows.max(-1).values * 0.5 + (torch.logsumexp(rows * 2, -1) / 2) * 0.5, rows


class ResNetBaseline(nn.Module):
    """Whole-image ResNet-18 with 8 sigmoid outputs, as in published IFE work."""

    def __init__(self, drop=0.1):
        super().__init__()
        import timm
        self.net = timm.create_model("resnet18", pretrained=False, num_classes=N_PATTERNS, drop_rate=drop)

    def forward(self, x):
        return self.net(normalise(x)), None


def build(name: str) -> nn.Module:
    return {"lanenet": LaneNet, "resnet18": ResNetBaseline}[name]()


def loss_fn(logits, rows, y, band, dense_weight=1.0, smoothing=0.01, sigma=2.5):
    """Sample-level BCE + per-row localisation of each clone's band."""
    loss = F.binary_cross_entropy_with_logits(logits, y * (1 - 2 * smoothing) + smoothing)
    if rows is None or dense_weight == 0:
        return loss
    n = rows.shape[-1]
    pos = (torch.arange(n, device=y.device) + 0.5) * OUT_H / n - 0.5
    b = torch.where(band.isnan(), torch.full_like(band, -1e4), band)
    sigma = sigma[:, None, None] if torch.is_tensor(sigma) else sigma
    t = torch.exp(-(pos[None, None] - b[..., None]) ** 2 / (2 * sigma ** 2)) * y[..., None]
    known = ~(y.bool() & band.isnan())            # present but position not annotated: no row target
    p = torch.sigmoid(rows)
    bce = F.binary_cross_entropy_with_logits(rows, t, reduction="none")
    focal = (bce * (t - p).abs() ** 2 * known[..., None]).sum((1, 2)).mean() / 8
    return loss + dense_weight * focal
