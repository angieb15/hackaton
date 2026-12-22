"""Compare trained runs and the rule baseline under held-out degradations (validation fold)."""
import argparse, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
import numpy as np, pandas as pd, torch
import rule_baseline as rb
from ife import stress
from ife.data import PROCESSED, load_manifest
from ife.labels import PATTERNS
from ife.metrics import summarise
from ife.model import build
from ife.train import device, predict


def load_run(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = build(ck["model"]); m.load_state_dict(ck["state"])
    return m.to(device()).eval()


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("runs", nargs="+"); a.add_argument("--fold", type=int, default=0)
    a.add_argument("--seed", type=int, default=0); a.add_argument("--no-rule", action="store_true"); a = a.parse_args()
    d = load_manifest(); ix = np.flatnonzero(d.fold == a.fold)
    X = np.load(PROCESSED / "crops.npy", mmap_mode="r")[ix]; y = d.loc[ix, PATTERNS].to_numpy(bool)
    models = {r: load_run(ROOT / "runs" / r / f"fold{a.fold}_s{a.seed}" / "model.pt") for r in a.runs}
    rows = []
    for name in stress.SUITE:
        Z = stress.apply(name, X); row = {"condition": name}
        if not a.no_rule:
            row["rule"] = summarise(rb.predict(rb.responses(Z), .06), y)["exact"]
        t = torch.from_numpy(Z).permute(0, 3, 1, 2)
        for r, m in models.items():
            row[r] = summarise(predict(m, t, device()), y)["exact"]
        rows.append(row); print({k: v if isinstance(v, str) else round(float(v) * 100, 2) for k, v in row.items()}, flush=True)
    t = pd.DataFrame(rows).set_index("condition"); t.loc["MEAN (degraded)"] = t.iloc[1:].mean()
    print((t * 100).round(2).to_string())
    (ROOT / "training/lanenet/reports").mkdir(exist_ok=True); t.to_csv(ROOT / "training/lanenet/reports" / f"stress_fold{a.fold}.csv")
