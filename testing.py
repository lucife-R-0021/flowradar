#!/usr/bin/env python3
"""Evaluate examples/miner_commit submissions on a labeled flow-metrics CSV."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

REPO_ROOT = Path(__file__).resolve().parent
SUBMISSIONS_PATH = REPO_ROOT / "examples/miner_commit/src/commit/submissions.py"


def load_detect_vpn():
    if not SUBMISSIONS_PATH.is_file():
        raise FileNotFoundError(f"Missing submission module: {SUBMISSIONS_PATH}")
    spec = importlib.util.spec_from_file_location("commit_submissions", SUBMISSIONS_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {SUBMISSIONS_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["commit_submissions"] = module
    spec.loader.exec_module(module)
    return module.detect_vpn


def evaluate_dataset(dataset: Path, detect_vpn) -> dict:
    df = pd.read_csv(dataset)
    if "is_vpn" not in df.columns:
        raise ValueError(f"{dataset} must contain an 'is_vpn' label column")

    y_true = df["is_vpn"].astype(bool).to_numpy()
    feature_cols = [c for c in df.columns if c != "is_vpn"]
    y_pred = [
        bool(detect_vpn(row[feature_cols].to_dict()))
        for _, row in df.iterrows()
    ]

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[False, True]).ravel()
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    accuracy = float(accuracy_score(y_true, y_pred))

    return {
        "dataset": str(dataset),
        "rows": len(df),
        "vpn_rate": float(y_true.mean()),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "y_true": y_true,
        "y_pred": y_pred,
    }


def print_metrics(metrics: dict, *, show_report: bool) -> None:
    print(f"Dataset: {metrics['dataset']}")
    print(f"Rows: {metrics['rows']:,}  VPN rate: {metrics['vpn_rate']:.4f}")
    print(f"TP: {metrics['tp']:,}  TN: {metrics['tn']:,}  FP: {metrics['fp']:,}  FN: {metrics['fn']:,}")
    print(
        f"Precision: {metrics['precision']:.4f}  "
        f"Recall: {metrics['recall']:.4f}  "
        f"F1: {metrics['f1']:.4f}  "
        f"Accuracy: {metrics['accuracy']:.4f}"
    )
    if show_report:
        print()
        print(classification_report(metrics["y_true"], metrics["y_pred"], digits=4))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate miner commit submissions.py on a labeled CSV dataset."
    )
    parser.add_argument(
        "dataset",
        type=Path,
        help="Path to CSV with flow features and is_vpn label column",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Print sklearn classification report",
    )
    args = parser.parse_args()

    dataset = args.dataset.resolve()
    if not dataset.is_file():
        print(f"Error: dataset not found: {dataset}", file=sys.stderr)
        return 1

    detect_vpn = load_detect_vpn()
    metrics = evaluate_dataset(dataset, detect_vpn)
    print_metrics(metrics, show_report=args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
