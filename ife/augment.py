"""Batched GPU augmentation, designed around how IFE gels actually vary.

Physics-aware steps work in optical density (OD = -log intensity / background),
where stain adds up linearly:
  * lane permutation: swapping κ/λ lanes (or G/A/M lanes) together with the
    labels gives a valid gel, balances rare isotypes and stops the network from
    associating an isotype with a typical migration height;
  * serum mixing: adding the OD of two sera gives the gel of a serum that holds
    both sets of clones, a source of new bi/triclonal combinations.
Photometric and geometric steps randomise the acquisition (domain randomisation).
"""
from __future__ import annotations
import math
from dataclasses import dataclass
import torch
import torch.nn.functional as F
from . import geometry as geo

OUT_H, OUT_W = 224, 208


@dataclass
class AugConfig:
    lane_perm: float = 0.5
    mix: float = 0.15
    transplant: float = 0.5
    tilt: float = 4.0            # degrees
    resample: float = 0.35
    vzoom: float = 0.0           # log-range of vertical zoom: varies band thickness and spacing
    geometric: bool = True
    photometric: bool = True
    artefacts: bool = True


def background(x):
    """Per-sample, per-channel background level (bright quantile)."""
    return x[:, :, ::8, ::8].flatten(2).quantile(0.8, dim=2)[..., None, None].clamp_min(0.05)


def permute_lanes(x, y, band, p):
    """Swap κ/λ and shuffle G/A/M lane strips, moving labels consistently."""
    B, dev = len(x), x.device
    centre = [int(round((c * geo.CELL_W + geo.MARGIN) * geo.X_SCALE)) for c in geo.LANE_X]
    hw = 16
    heavy = torch.stack([torch.randperm(3) for _ in range(B)])
    light = torch.stack([torch.randperm(2) for _ in range(B)])
    keep = torch.rand(B) >= p
    heavy[keep], light[keep] = torch.arange(3), torch.arange(2)
    # source lane feeding each destination lane
    src = torch.cat([heavy + 1, light + 4], 1)
    offs = torch.arange(-hw, hw)
    cols = torch.arange(x.shape[-1]).repeat(B, 1)
    for j in range(5):
        cols[:, centre[j + 1] - hw:centre[j + 1] + hw] = (torch.tensor(centre)[src[:, j]])[:, None] + offs
    x = x.gather(3, cols.to(dev)[:, None, None].expand(-1, x.shape[1], x.shape[2], -1))
    h = torch.arange(3)
    pat = torch.empty(B, 8, dtype=torch.long)
    for i in range(3):
        for k in range(2):
            pat[:, 2 * i + k] = 2 * heavy[:, h[i]] + light[:, k]
    pat[:, 6:] = 6 + light
    pat = pat.to(dev)
    return x, y.gather(1, pat), band.gather(1, pat)


def mix_sera(x, y, band, p):
    """Superimpose a second serum in OD space (labels: union)."""
    B, dev = len(x), x.device
    j = torch.randperm(B, device=dev)
    # skip pairs sharing a pattern: the merged band position would be ambiguous
    on = (torch.rand(B, device=dev) < p) & ((y * y[j]).sum(1) == 0) & ((y + y[j]).sum(1) <= 3)
    w = on.float()[:, None, None, None] * (0.6 + 0.4 * torch.rand(B, 1, 1, 1, device=dev))
    t = (x[j] / background(x[j])).clamp(0.02, 1.0)
    on = on[:, None]
    return x * t ** w, torch.where(on, torch.maximum(y, y[j]), y), \
        torch.where(on, torch.where(band.isnan(), band[j], band), band)


CENTRES = [int(round((c * geo.CELL_W + geo.MARGIN) * geo.X_SCALE)) for c in geo.LANE_X]
HALF = 14                                                     # half width of a lane strip
SEGMENTS = [(c - HALF, c + HALF) for c in CENTRES]            # ELP, G, A, M, K, L
GAPS = [(0, SEGMENTS[0][0])] + [(SEGMENTS[i][1], SEGMENTS[i + 1][0]) for i in range(5)] + [(SEGMENTS[5][1], geo.CROP_W)]


def occupied(y):
    """N,6 bool: lanes that carry a monoclonal band (ELP shows every clone)."""
    y = y.bool()
    return torch.stack([y.any(1), y[:, 0] | y[:, 1], y[:, 2] | y[:, 3], y[:, 4] | y[:, 5],
                        y[:, 0::2].any(1), y[:, 1::2].any(1)], 1)


def transplant(x, y, domain, p):
    """Swap band-free lanes and inter-lane gaps between gels of the same source.

    The diagnosis is unchanged, but background artefacts no longer go with it, so
    the network cannot use them as a shortcut."""
    dev, bg, occ, out = x.device, background(x), occupied(y), x.clone()
    for k, (a, b) in enumerate(GAPS + SEGMENTS):
        j = torch.arange(len(x), device=dev)
        for d in domain.unique():
            ix = (domain == d).nonzero()[:, 0]
            j[ix] = ix[torch.randperm(len(ix), device=dev)]
        on = torch.rand(len(x), device=dev) < p
        if k >= len(GAPS):
            on &= ~occ[:, k - len(GAPS)] & ~occ[j, k - len(GAPS)]
        strip = x[j, :, :, a:b] / bg[j] * bg
        out[:, :, :, a:b] = torch.where(on[:, None, None, None], strip, out[:, :, :, a:b])
    return out


def resample(x, p):
    """Random loss of resolution (small scans, phone pictures, generator textures)."""
    f = 2 + 2.5 * float(torch.rand(()))
    H, W = x.shape[-2:]
    low = F.interpolate(x, size=(int(H / f), int(W / f)), mode="bilinear", antialias=False)
    low = F.interpolate(low, size=(H, W), mode="bilinear")
    return torch.where((torch.rand(len(x), device=x.device) < p)[:, None, None, None], low, x)


ZOOM_ROW = 190                   # zoom centre, chosen so that every band height stays inside the frame


def warp(x, band, train=True, tilt=4.0, vzoom=0.0):
    """Crop to OUT_H x OUT_W with random affine jitter; tracks band rows."""
    x = x.contiguous()   # see grid_sample note in README: MPS silently corrupts permuted inputs
    B, dev = len(x), x.device
    H, W = x.shape[-2:]
    u = (lambda a: (torch.rand(B, device=dev) * 2 - 1) * a) if train else (lambda a: torch.zeros(B, device=dev))
    ang, sx, sy = u(math.radians(1.5)), 1 + u(0.06), 1 + u(0.08)
    tx, ty, shear = u(6.0), u(9.0), u(0.015)
    if train and vzoom:
        z = torch.exp(u(vzoom)); sy = sy * z
        ty = ty + (ZOOM_ROW - (H - 1) / 2) * (1 - z)
    yy, xx = torch.meshgrid(torch.arange(OUT_H, device=dev) - (OUT_H - 1) / 2,
                            torch.arange(OUT_W, device=dev) - (OUT_W - 1) / 2, indexing="ij")
    xx, yy = xx[None].float(), yy[None].float()
    v = lambda t: t[:, None, None]
    # canonical x is stored at half scale, hence the 1/X_SCALE factors
    sxx = v(sx) * xx - v(ang) * yy * geo.X_SCALE + v(tx) + (W - 1) / 2
    slope = (ang + u(math.radians(tilt))) / geo.X_SCALE + shear
    syy = v(sy) * yy + v(slope) * xx + v(ty) + (H - 1) / 2
    grid = torch.stack([sxx / (W - 1) * 2 - 1, syy / (H - 1) * 2 - 1], -1)
    # clamping the grid is border padding, which MPS does not implement
    out = F.grid_sample(x, grid.clamp(-1, 1), mode="bilinear", padding_mode="zeros", align_corners=True)
    band = (band - (H - 1) / 2 - ty[:, None]) / sy[:, None] + (OUT_H - 1) / 2
    return out, band


def _blur(x, sigma):
    k = torch.arange(-5, 6, device=x.device).float()
    g = torch.exp(-k ** 2 / (2 * sigma[:, None].clamp_min(0.05) ** 2))
    g = g / g.sum(1, keepdim=True)
    B, C, H, W = x.shape
    g = g.repeat_interleave(C, 0)
    z = x.reshape(1, B * C, H, W)
    z = F.conv2d(F.pad(z, (0, 0, 5, 5), mode="replicate"), g[:, None, :, None], groups=B * C)
    z = F.conv2d(F.pad(z, (5, 5, 0, 0), mode="replicate"), g[:, None, None, :], groups=B * C)
    return z.reshape(B, C, H, W)


def photometric(x):
    B, dev = len(x), x.device
    r = lambda *s: torch.rand(B, *s, device=dev)
    bg = background(x)
    od = -torch.log((x / bg).clamp(0.01, 1.5))
    od = od * torch.exp((r(1, 1, 1) * 2 - 1) * 0.5)                       # stain strength
    M = torch.eye(3, device=dev) + (r(3, 3) * 2 - 1) * 0.15               # stain hue
    od = torch.einsum("bij,bjhw->bihw", M, od)
    new_bg = (bg + (r(3, 1, 1) * 2 - 1) * 0.12 + (r(1, 1, 1) * 2 - 1) * 0.15).clamp(0.35, 1.05)
    x = new_bg * torch.exp(-od)
    field = F.interpolate(r(1, 3, 3) * 2 - 1, size=x.shape[-2:], mode="bicubic", align_corners=True)
    x = x * (1 + field * 0.15 * r(1, 1, 1))                              # uneven lighting
    x = x.clamp(1e-3, 1.2) ** torch.exp((r(1, 1, 1) * 2 - 1) * 0.35)      # gamma
    grey = (r(1, 1, 1) < 0.2).float()
    x = x * (1 - grey) + x.mean(1, keepdim=True) * grey
    x = _blur(x, r() * 1.8 * (r() < 0.6))
    return x + torch.randn_like(x) * 0.05 * r(1, 1, 1) ** 2


def artefacts(x):
    """Dust specks, bubbles and scratches; never tall enough to fake a band."""
    B, _, H, W = x.shape
    dev = x.device
    yy, xx = torch.meshgrid(torch.arange(H, device=dev).float(), torch.arange(W, device=dev).float(), indexing="ij")
    for _ in range(3):
        cx, cy = torch.rand(B, 1, 1, device=dev) * W, torch.rand(B, 1, 1, device=dev) * H
        rad = 1 + 6 * torch.rand(B, 1, 1, device=dev) ** 3
        m = torch.sigmoid((rad - torch.sqrt(((xx - cx) * 2) ** 2 + (yy - cy) ** 2)) * 2)
        m = m * (torch.rand(B, 1, 1, device=dev) < 0.4)
        tone = torch.where(torch.rand(B, 1, 1, device=dev) < 0.7, 0.25, 0.95)
        x = x * (1 - m[:, None]) + (m * tone)[:, None]
    a = (torch.rand(B, 1, 1, device=dev) * 2 - 1) * 1.2
    d = (yy - H * torch.rand(B, 1, 1, device=dev) - a * (xx - W / 2)).abs()
    m = torch.exp(-d ** 2) * (torch.rand(B, 1, 1, device=dev) < 0.15) * (a.abs() > 0.1) * 0.5
    return x + (0.95 - x) * m[:, None]


def augment(x_u8, y, band, cfg: AugConfig, domain=None):
    """uint8 crops -> augmented float images in [0,1] plus moved labels."""
    x = x_u8.float() / 255
    if cfg.lane_perm:
        x, y, band = permute_lanes(x, y, band, cfg.lane_perm)
    if cfg.transplant:
        x = transplant(x, y, torch.zeros(len(x), device=x.device) if domain is None else domain, cfg.transplant)
    if cfg.mix:
        x, y, band = mix_sera(x, y, band, cfg.mix)
    x, band = warp(x, band, train=cfg.geometric, tilt=cfg.tilt, vzoom=cfg.vzoom)
    if cfg.resample:
        x = resample(x, cfg.resample)
    if cfg.photometric:
        x = photometric(x)
    if cfg.artefacts:
        x = artefacts(x)
    return x.clamp(0, 1), y, band


def plain(x_u8):
    x = x_u8.float() / 255
    return warp(x, torch.zeros(len(x), 8, device=x.device), train=False)[0]
