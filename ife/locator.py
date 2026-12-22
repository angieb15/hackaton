"""Find the 3x3 sample grid in a raw photo (no quads needed at inference).

The 16 registration marks look alike, so the network works coarse-to-fine: a
global branch regresses roughly where each mark is, and an encoder-decoder
heatmap refines it locally. A RANSAC homography through them gives every sample's position, and its
residual tells us when a photo does not look like a gel of this layout.

python -m ife.locator --epochs 60      # trains on development gels only
"""
from __future__ import annotations
import argparse, math, time
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import geometry as geo
from .paths import DATA, PROCESSED, WEIGHTS

MARKS = np.float32([[x, y] for y in (12, 268, 524, 761) for x in (4, 415, 825, 1236)])
IN_W, IN_H, STRIDE = 448, 336, 4


def _block(a, b, s=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, s, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU(),
                         nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU())


class MarkNet(nn.Module):
    def __init__(self, w=16):
        super().__init__()
        self.d1, self.d2 = _block(3, w, 2), _block(w, 2 * w, 2)
        self.d3, self.d4, self.d5 = _block(2 * w, 4 * w, 2), _block(4 * w, 6 * w, 2), _block(6 * w, 8 * w, 2)
        self.u4, self.u3, self.u2 = _block(14 * w, 6 * w), _block(10 * w, 4 * w), _block(6 * w, 4 * w)
        self.out = nn.Conv2d(4 * w, 16, 1)
        self.squeeze = nn.Sequential(nn.Conv2d(8 * w, 32, 1, bias=False), nn.BatchNorm2d(32), nn.SiLU(), nn.Flatten())
        self.glob = nn.Sequential(nn.Linear(32 * 11 * 14, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU())
        self.coarse = nn.Linear(256, 32)
        self.back = nn.Linear(256, 8 * w)
        self.register_buffer("size", torch.tensor([IN_W, IN_H]).float())

    def forward(self, x):
        """-> (heatmap logits, coarse mark positions in network-input pixels)"""
        up = lambda a, b: torch.cat([F.interpolate(a, size=b.shape[-2:], mode="nearest"), b], 1)
        a = self.d2(self.d1((x - 0.7) / 0.25))
        b = self.d3(a); c = self.d4(b); e = self.d5(c)
        g = self.glob(self.squeeze(e))
        pts = (self.coarse(g).reshape(-1, 16, 2) + .5) * self.size
        e = e + self.back(g)[..., None, None]
        return self.out(self.u2(up(self.u3(up(self.u4(up(e, c)), b)), a))), pts


def decode(hm, coarse=None, sigma=6.0):
    """Heatmap logits -> (points in network-input pixels, confidence).

    `coarse` positions act as a soft prior (sigma in heatmap cells) that keeps
    each mark from jumping to one of its look-alikes."""
    B, K, h, w = hm.shape
    ys, xs = torch.arange(h, device=hm.device).float(), torch.arange(w, device=hm.device).float()
    if coarse is not None:
        c = (coarse + .5) / STRIDE - .5
        hm = hm - ((xs[None, None, None] - c[..., 0, None, None]) ** 2 + (ys[None, None, :, None] - c[..., 1, None, None]) ** 2) / (2 * sigma ** 2)
    p = hm.flatten(2).softmax(-1).reshape(B, K, h, w)
    i = p.flatten(2).argmax(-1); cy, cx = (i // w).float(), (i % w).float()
    m = ((ys[None, None, :, None] - cy[..., None, None]).abs() <= 2) & ((xs[None, None, None] - cx[..., None, None]).abs() <= 2)
    q = p * m; s = q.sum((2, 3))
    x = (q.sum(2) * xs).sum(-1) / s; y = (q.sum(3) * ys).sum(-1) / s
    return torch.stack([(x + .5) * STRIDE - .5, (y + .5) * STRIDE - .5], -1), s


def shrink(photo):
    return cv2.resize(photo, (IN_W, IN_H), interpolation=cv2.INTER_AREA)


class Locator:
    def __init__(self, path=WEIGHTS / "locator.pt", dev="cpu"):
        self.net = MarkNet().to(dev).eval(); self.dev = dev
        self.net.load_state_dict(torch.load(path, map_location=dev, weights_only=True))

    @torch.no_grad()
    def __call__(self, photo: np.ndarray):
        """RGB photo -> (canonical->photo homography or None, quality dict)."""
        h, w = photo.shape[:2]
        x = torch.from_numpy(shrink(photo)).permute(2, 0, 1)[None].contiguous().float().to(self.dev) / 255
        pts, conf = (t[0].cpu().numpy() for t in decode(*self.net(x)))
        pts = (pts + .5) * [w / IN_W, h / IN_H] - .5
        ok = conf > 0.3
        if ok.sum() < 6:
            return None, {"marks": int(ok.sum()), "residual_px": float("inf")}
        H, inl = cv2.findHomography(MARKS[ok], np.float32(pts[ok]), cv2.RANSAC, 8.0 * w / 1800)
        if H is None:
            return None, {"marks": 0, "residual_px": float("inf")}
        inl = inl.ravel().astype(bool)
        r = np.linalg.norm(cv2.perspectiveTransform(MARKS[ok][None], H)[0] - pts[ok], axis=1)
        return H, {"marks": int(inl.sum()), "residual_px": float(np.median(r[inl]))}


def _random_homography(B, strong=1.0):
    """Output pixel -> input pixel maps, plus their inverses for the marks."""
    src = np.float32([[0, 0], [IN_W, 0], [IN_W, IN_H], [0, IN_H]]); A = []
    for _ in range(B):
        a, s = math.radians(np.random.uniform(-12, 12) * strong), np.random.uniform(.72, 1.15)
        R = s * np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        c = np.array([IN_W / 2, IN_H / 2])
        dst = (src - c) @ R.T + c + np.random.uniform(-.1, .1, 2) * [IN_W, IN_H] + np.random.uniform(-.03, .03, (4, 2)) * IN_W
        A.append(cv2.getPerspectiveTransform(src, np.float32(dst)))
    A = np.stack(A)
    return np.linalg.inv(A), A


def _warp(x, inv):
    x = x.contiguous()   # MPS grid_sample silently corrupts permuted inputs
    B = len(x); dev = x.device
    yy, xx = torch.meshgrid(torch.arange(IN_H, device=dev).float(), torch.arange(IN_W, device=dev).float(), indexing="ij")
    p = torch.stack([xx, yy, torch.ones_like(xx)], -1).reshape(1, -1, 3) @ torch.tensor(inv, dtype=torch.float32, device=dev).transpose(1, 2)
    p = p[..., :2] / p[..., 2:]
    g = torch.stack([(p[..., 0] + .5) / IN_W * 2 - 1, (p[..., 1] + .5) / IN_H * 2 - 1], -1).reshape(B, IN_H, IN_W, 2)
    return F.grid_sample(x, g, padding_mode="zeros", align_corners=False)


def load_gels(d):
    Hs = np.load(PROCESSED / "homographies.npz"); g = d.drop_duplicates("image")

    def one(r):
        im = cv2.cvtColor(cv2.imread(str(DATA / "raw" / r.path)), cv2.COLOR_BGR2RGB)
        h, w = im.shape[:2]
        m = cv2.perspectiveTransform(MARKS[None], Hs[r.image].reshape(3, 3))[0]
        return shrink(im), (m + .5) * [IN_W / w, IN_H / h] - .5
    with ThreadPoolExecutor(6) as ex:
        X, M = zip(*ex.map(one, g.itertuples()))
    return torch.from_numpy(np.stack(X)).permute(0, 3, 1, 2).contiguous(), np.stack(M).astype(np.float32), g.fold.to_numpy()


def main():
    from .data import TEST_FOLD, load_manifest
    from .train import device
    a = argparse.ArgumentParser(); a.add_argument("--epochs", type=int, default=60); a.add_argument("--bs", type=int, default=16)
    a = a.parse_args(); torch.manual_seed(0); np.random.seed(0)
    d = load_manifest(); X, M, fold = load_gels(d[d.fold != TEST_FOLD])
    dev = device(); va = fold == 0; tr = np.flatnonzero(~va); X = X.to(dev)
    net = MarkNet().to(dev); steps = len(tr) // a.bs
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=.02)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps * a.epochs)
    gy, gx = torch.meshgrid(torch.arange(IN_H // STRIDE, device=dev).float(), torch.arange(IN_W // STRIDE, device=dev).float(), indexing="ij")

    def batch(ix):
        inv, A = _random_homography(len(ix))
        x = _warp(X[torch.as_tensor(ix, device=dev)].float() / 255, inv)
        m = np.stack([cv2.perspectiveTransform(M[i][None], h)[0] for i, h in zip(ix, A)])
        r = lambda *s: torch.rand(len(ix), *s, device=dev)
        x = (x * (1 + (r(3, 1, 1) - .5) * .3) + (r(1, 1, 1) - .5) * .2).clamp(1e-3, 1) ** torch.exp((r(1, 1, 1) - .5) * .8)
        return x + torch.randn_like(x) * .04 * r(1, 1, 1), torch.tensor(m, device=dev, dtype=torch.float32)

    def check(aug):
        net.eval(); err = []
        with torch.no_grad():
            v = np.flatnonzero(va)
            for i in range(0, len(v), 16):
                ix = v[i:i + 16]
                x, m = batch(ix) if aug else (X[torch.as_tensor(ix, device=dev)].float() / 255, torch.tensor(M[ix], device=dev))
                err.append((decode(*net(x))[0] - m).norm(dim=-1).cpu() * 1800 / IN_W)
        e = torch.cat(err); net.train()
        return f"median {e.median():.2f}px p95 {e.flatten().quantile(.95):.2f}px"

    for ep in range(a.epochs):
        t0, tot = time.time(), 0.0
        for ix in np.array_split(np.random.permutation(tr), steps):
            x, m = batch(ix)
            c = (m + .5) / STRIDE - .5
            t = torch.exp(-((gx - c[..., 0, None, None]) ** 2 + (gy - c[..., 1, None, None]) ** 2) / 2)
            s = t.sum((2, 3)); on = s > 1                       # ignore marks outside the frame
            hm, coarse = net(x)
            lp = hm.flatten(2).log_softmax(-1)
            loss = 10 * F.smooth_l1_loss(coarse / 100, m / 100, beta=.05) - ((t.flatten(2) / s[..., None].clamp_min(1e-6) * lp).sum(-1) * on).sum() / on.sum()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tot += loss.detach()
        if ep % 10 == 9 or ep == a.epochs - 1:
            print(f"ep {ep} loss {float(tot) / steps:.3f} {time.time() - t0:.1f}s | val plain {check(False)} | val augmented {check(True)}", flush=True)
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, WEIGHTS / "locator.pt")


if __name__ == "__main__":
    main()
