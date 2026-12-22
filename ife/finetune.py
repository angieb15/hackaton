"""Adapt the shipped networks to one lab, from its own verified samples only.

The original training pictures are not shipped, so three things protect what the networks already know:
  * every step starts from the shipped weights, with a small learning rate and frozen batch statistics;
  * on samples the shipped networks already read correctly, their scores are kept as an extra target;
  * the result keeps three quarters of the shipped weights and a quarter of the adapted ones (WiSE-FT,
    Wortsman et al. 2022). Measured on 180 heavily faded gels: a larger share helps those gels a little
    more, but makes the networks unsure on other kinds of pictures.
The augmentation of the original training (lane swaps, serum mixing, tilt, light, blur) is reused, so that a
new case teaches more than its own type.
"""
from __future__ import annotations
import copy
import numpy as np
import torch
import torch.nn.functional as F
from .augment import AugConfig, augment, plain
from .model import build, loss_fn
from .paths import LOCK

STEPS, BATCH, LR, KEEP, BLEND = 60, 24, 3e-4, 1.0, 0.25   # BLEND: share of the adapted weights


def _freeze_statistics(net):
    for m in net.modules():
        if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
            m.eval()


def finetune(states, crops, y, weights, dev, steps=STEPS, progress=lambda f: None, seed=0):
    """states: the shipped networks; crops: uint8 N,H,W,3; y: N,8; weights: N. -> adapted states.

    The lock is taken for one step at a time, so that new scans are still read during training."""
    torch.manual_seed(seed); np.random.seed(seed)
    X = torch.from_numpy(np.ascontiguousarray(crops)).permute(0, 3, 1, 2).contiguous()
    Y, w = torch.from_numpy(np.asarray(y, np.float32)), torch.from_numpy(np.asarray(weights, np.float32))
    # rare answers are drawn more often, as in the original training
    _, inv, n = np.unique(Y.numpy(), axis=0, return_inverse=True, return_counts=True)
    w = w / torch.from_numpy(np.sqrt(n[inv.ravel()]).astype(np.float32))
    cfg, out = AugConfig(mix=.3, vzoom=.25), []
    for m, state in enumerate(states):
        with LOCK:
            old = build("lanenet"); old.load_state_dict(state); old.to(dev).eval()
            net = copy.deepcopy(old); net.train(); _freeze_statistics(net)
            right, rows = [], []
            with torch.no_grad():
                for i in range(0, len(X), 64):
                    a, r = old(plain(X[i:i + 64].to(dev)))
                    right.append(((a > 0).cpu() == Y[i:i + 64].bool()).all(1)); rows.append(r.argmax(-1).cpu())
        right, rows = torch.cat(right), torch.cat(rows)
        # where the shipped network is right, the height it found is a usable target; elsewhere it is left open
        band = ((rows + .5) * 2 - .5 + 17).float()
        band[~(Y.bool() & right[:, None])] = float("nan")
        opt = torch.optim.AdamW([p for p in net.parameters()], LR, weight_decay=.01)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps, pct_start=.2)
        for s in range(steps):
            ix = torch.multinomial(w, BATCH, replacement=True)
            with LOCK:
                x, t, b = augment(X[ix].to(dev), Y[ix].to(dev), band[ix].to(dev), cfg)
                logits, r = net(x)
                loss = loss_fn(logits, r, t, b)
                with torch.no_grad():
                    q = torch.sigmoid(old(x)[0])
                    same = ((q >= .5) == t.bool()).all(1).float()
                loss = loss + KEEP * (F.binary_cross_entropy_with_logits(logits, q, reduction="none").mean(1) * same).mean()
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step(); sched.step()
            progress((m + (s + 1) / steps) / len(states))
        new = {k: v.detach().cpu() for k, v in net.state_dict().items()}
        out.append({k: (state[k] * (1 - BLEND) + new[k] * BLEND) if state[k].is_floating_point() else state[k] for k in state})
    return out
