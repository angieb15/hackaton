"""Train one configuration on one fold (or on all development data).

python -m ife.train --name lanenet --fold 0 --sources gels,strips
"""
from __future__ import annotations
import argparse, copy, json, time
import numpy as np
import torch
from .augment import AugConfig, augment, plain
from .data import TEST_FOLD, load_manifest, load_samples, load_strip_manifest, load_strips
from .metrics import summarise
from .model import build, loss_fn
from .paths import RUNS
from .predict import device

SOURCES = {"gels": (load_manifest, load_samples), "strips": (load_strip_manifest, load_strips)}


@torch.no_grad()
def predict(model, x_u8, dev, bs=64):
    model.eval()
    return torch.cat([torch.sigmoid(model(plain(x_u8[i:i + bs].to(dev)))[0]).float().cpu()
                      for i in range(0, len(x_u8), bs)]).numpy()


class Ema:
    def __init__(self, model, decay=0.995):
        self.model, self.decay, self.n = copy.deepcopy(model).eval(), decay, 0

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for a, b in zip(self.model.state_dict().values(), model.state_dict().values()):
            a.lerp_(b, 1 - d) if a.dtype.is_floating_point else a.copy_(b)


def sampling_weights(y):
    """Inverse square-root frequency of the label set: rare isotypes are seen more often."""
    _, inv, n = np.unique(y.numpy(), axis=0, return_inverse=True, return_counts=True)
    return torch.from_numpy(1 / np.sqrt(np.maximum(n[inv.ravel()], 8))).float()


def fit(train, val, args, log=print):
    """train/val: dict source -> Samples."""
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = device(); model = build(args.model).to(dev); ema = Ema(model)
    cfg = AugConfig(lane_perm=args.lane_perm, mix=args.mix, transplant=args.transplant, tilt=args.tilt, resample=args.resample, vzoom=args.vzoom)
    pools = [(k, s.x.to(dev), s.y.to(dev), s.band.to(dev), s.sigma.to(dev), sampling_weights(s.y)) for k, s in train.items()]
    per = args.bs // len(pools)
    decay = [p for p in model.parameters() if p.ndim > 1]; rest = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd}, {"params": rest, "weight_decay": 0}], lr=args.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps * args.epochs, pct_start=0.15)
    hist = []
    for ep in range(args.epochs):
        t0, total = time.time(), 0.0
        model.train()
        draws = [torch.multinomial(w, args.steps * per, replacement=True).to(dev) for *_, w in pools]
        for s in range(args.steps):
            parts = [(x[i], y[i], b[i], g[i], torch.full((per,), k, device=dev))
                     for k, ((_, x, y, b, g, _), dr) in enumerate(zip(pools, draws)) for i in [dr[s * per:(s + 1) * per]]]
            xb, yb, bb, sg, dom = (torch.cat(t) for t in zip(*parts))
            xb, yb, bb = augment(xb, yb, bb, cfg, dom)
            logits, rows = model(xb)
            loss = loss_fn(logits, rows, yb, bb, args.dense, sigma=sg)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step(); ema.update(model); total += loss.detach()
        rec = {"epoch": ep, "loss": float(total) / args.steps, "sec": round(time.time() - t0, 1)}
        if val and (ep % 4 == 3 or ep == args.epochs - 1):
            for k, v in val.items():
                m = summarise(predict(ema.model, v.x, dev), v.y.numpy())
                rec.update({f"{k}_{n}": m[n] for n in ("exact", "macro_f1", "sens_any", "spec_any")})
        hist.append(rec); log(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))
    return ema.model, hist


def parser():
    a = argparse.ArgumentParser()
    a.add_argument("--name", required=True); a.add_argument("--model", default="lanenet")
    a.add_argument("--sources", default="gels,strips"); a.add_argument("--fold", default="0", help="0-4, or 'all'")
    a.add_argument("--epochs", type=int, default=12); a.add_argument("--steps", type=int, default=60)
    a.add_argument("--bs", type=int, default=64); a.add_argument("--lr", type=float, default=2e-3); a.add_argument("--wd", type=float, default=0.03)
    a.add_argument("--dense", type=float, default=1.0); a.add_argument("--lane-perm", type=float, default=0.5)
    a.add_argument("--mix", type=float, default=0.15); a.add_argument("--transplant", type=float, default=0.5)
    a.add_argument("--tilt", type=float, default=4.0); a.add_argument("--resample", type=float, default=0.35)
    a.add_argument("--vzoom", type=float, default=0.0); a.add_argument("--seed", type=int, default=0)
    return a


def main():
    args = parser().parse_args(); train, val = {}, {}
    for k, (manifest, load) in SOURCES.items():
        d = manifest(); fold = d.fold.to_numpy(); hold = -2 if args.fold == "all" else int(args.fold)
        if k in args.sources.split(","):
            train[k] = load((fold != TEST_FOLD) & (fold != hold), d)
        if hold >= 0:
            val[k] = load(fold == hold, d)            # always validate on both sources: the unseen one measures transfer
    out = RUNS / args.name / f"fold{args.fold}_s{args.seed}"; out.mkdir(parents=True, exist_ok=True)
    print(f"{args.name} fold={args.fold} train={ {k: len(s) for k, s in train.items()} } device={device()}", flush=True)
    model, hist = fit(train, val, args, log=lambda s: print(s, flush=True))
    torch.save({"model": args.model, "state": {k: v.cpu() for k, v in model.state_dict().items()}, "args": vars(args)}, out / "model.pt")
    (out / "history.json").write_text(json.dumps(hist, default=float))
    if val:
        from .strips import counterfactuals
        save = {}
        for k, v in val.items():
            save[f"{k}_prob"], save[f"{k}_y"] = predict(model, v.x, device()), v.y.numpy()
            for n, (x, y) in zip(("transplant", "erase"), counterfactuals(v.x, v.y)):
                p = predict(model, x, device()); save[f"{k}_{n}"] = p
                print(f"counterfactual {k} {n}: {((p >= .5) == y.numpy().astype(bool)).all(1).mean():.4f} correct", flush=True)
        np.savez(out / "val.npz", **save)


if __name__ == "__main__":
    main()
