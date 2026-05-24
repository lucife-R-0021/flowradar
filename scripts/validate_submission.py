#!/usr/bin/env python3
"""Quick F1 check for submissions.py against metrics.csv (no Docker)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, f1_score

REPO_ROOT = Path(__file__).resolve().parents[1]
SUBMISSION_SRC = REPO_ROOT / "src/flr_challenge/challenge/flowradar/src"
METRICS_PATH = REPO_ROOT / "volumes/storage/flowradar-challenge/data/metrics.csv"
MIT_PATH = REPO_ROOT / "volumes/storage/flowradar-challenge/data/MIT_network_flow_metrics.csv"


def _eval(df: pd.DataFrame, detect_vpn) -> None:
    y_true = df["is_vpn"].astype(bool)
    y_pred = [detect_vpn(row.drop("is_vpn").to_dict()) for _, row in df.iterrows()]
    print(f"  Rows: {len(df):,}")
    print(f"  F1: {f1_score(y_true, y_pred):.4f}")
    print(classification_report(y_true, y_pred, digits=4))


def main() -> None:
    sys.path.insert(0, str(SUBMISSION_SRC))
    from submissions import detect_vpn  # noqa: PLC0415

    print("metrics.csv (local /score replay):")
    _eval(pd.read_csv(METRICS_PATH), detect_vpn)
    print("\nMIT_network_flow_metrics.csv:")
    _eval(pd.read_csv(MIT_PATH), detect_vpn)


if __name__ == "__main__":
    main()
