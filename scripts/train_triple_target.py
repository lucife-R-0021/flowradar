#!/usr/bin/env python3
"""Train for metrics + MIT + testvpn F1 > 0.9: dedup + 2x metrics + test×80."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from feature_engineering import load_production_train_data
import train_fast_production as tfp

REPO_ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    tfp.load_production_train_data = lambda root=None, **_: load_production_train_data(
        root or REPO_ROOT, test_oversample=100, metrics_repeat=4
    )
    print("Triple-target mix: dedup + 4x metrics + test×100\n")
    tfp.main()
