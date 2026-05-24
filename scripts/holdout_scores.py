#!/usr/bin/env python3
"""Print holdout F1 for metrics / MIT / testvpn; exit 0 if all >= target."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

REPO_ROOT = Path(__file__).resolve().parents[1]
SUBMISSION_SRC = REPO_ROOT / "src/flr_challenge/challenge/flowradar/src"
DATA = REPO_ROOT / "volumes/storage/flowradar-challenge/data"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=float, default=0.91)
    args = parser.parse_args()

    sys.path.insert(0, str(SUBMISSION_SRC))
    from submissions import detect_vpn  # noqa: PLC0415

    sets = [
        ("metrics", "metrics.csv"),
        ("mit", "MIT_network_flow_metrics.csv"),
        ("testvpn", "test_vpn_data_sampled.csv"),
    ]
    scores: dict[str, float] = {}
    for name, fname in sets:
        df = pd.read_csv(DATA / fname)
        y = df["is_vpn"].astype(bool)
        pred = [detect_vpn(r.drop("is_vpn").to_dict()) for _, r in df.iterrows()]
        scores[name] = float(f1_score(y, pred))

    print("Holdout F1 (NOT used in training):")
    ok = True
    for name, f1 in scores.items():
        mark = "OK" if f1 >= args.target else "BELOW"
        print(f"  {name}: {f1:.4f}  [{mark} target {args.target}]")
        if f1 < args.target:
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
