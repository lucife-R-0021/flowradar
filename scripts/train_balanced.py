#!/usr/bin/env python3
"""Balanced train: dedup (MIT) + 1x metrics + testvpn — target metrics & MIT F1 > 0.9."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from feature_engineering import load_production_train_data
from train_fast_production import HIDDEN, MAX_ITER, REPO_ROOT, main as _fast_main

# Override load in fast train by calling shared logic
if __name__ == "__main__":
    import train_fast_production as tfp

    _orig = tfp.load_production_train_data
    tfp.load_production_train_data = lambda root=None, **_: load_production_train_data(
        root or REPO_ROOT, test_oversample=60, metrics_repeat=1
    )
    print("Balanced mix: dedup + 1x metrics + test×60\n")
    tfp.main()
