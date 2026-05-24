#!/usr/bin/env python3
"""Evaluate submissions.py F1 on one or more CSV holdout files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score

REPO_ROOT = Path(__file__).resolve().parents[1]
SUBMISSION_SRC = REPO_ROOT / "src/flr_challenge/challenge/flowradar/src"
DATA_DIR = REPO_ROOT / "volumes/storage/flowradar-challenge/data"

DEFAULT_TEST_FILES = [
    ("metrics (score replay)", "metrics.csv"),
    ("MIT", "MIT_network_flow_metrics.csv"),
    ("testvpn", "test_vpn_data_sampled.csv"),
]


def eval_file(path: Path, detect_vpn) -> dict:
    df = pd.read_csv(path)
    y = df["is_vpn"].astype(bool)
    pred = [detect_vpn(row.drop("is_vpn").to_dict()) for _, row in df.iterrows()]
    return {
        "rows": len(df),
        "vpn_rate": float(y.mean()),
        "f1": float(f1_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "y_true": y,
        "y_pred": pred,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        action="append",
        metavar="LABEL:filename.csv",
        help="Extra test file as label:filename under data dir",
    )
    parser.add_argument("--report", action="store_true", help="Print sklearn classification_report")
    args = parser.parse_args()

    sys.path.insert(0, str(SUBMISSION_SRC))
    from submissions import detect_vpn  # noqa: PLC0415

    tests = list(DEFAULT_TEST_FILES)
    if args.data:
        tests = [tuple(s.split(":", 1)) for s in args.data]

    print("Submission eval\n")
    for label, filename in tests:
        path = DATA_DIR / filename
        if not path.exists():
            print(f"{label}: MISSING {path}")
            continue
        print(f"=== {label} ({filename}) ===")
        m = eval_file(path, detect_vpn)
        print(f"  rows={m['rows']:,}  vpn_rate={m['vpn_rate']:.4f}")
        print(
            f"  F1={m['f1']:.4f}  precision={m['precision']:.4f}  recall={m['recall']:.4f}"
        )
        if args.report:
            print(classification_report(m["y_true"], m["y_pred"], digits=4))
        print()


if __name__ == "__main__":
    main()
