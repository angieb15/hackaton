"""Where the package finds its files. Nothing here needs PyTorch or pandas."""
from __future__ import annotations
import os
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = Path(getattr(sys, "_MEIPASS", ROOT)) / "models" / "ife"     # trained models; inside the .app when packaged
DATA = Path(os.environ.get("IFE_DATA", ROOT / "data"))                # training pictures (only to retrain from scratch)
PROCESSED = DATA / "processed"
RUNS = ROOT / "runs"                                                   # output of training runs
LOCK = threading.RLock()                                               # one network call at a time (GPU and threads)
