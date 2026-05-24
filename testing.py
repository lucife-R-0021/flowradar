#!/usr/bin/env python3
"""Evaluate examples/miner_commit submissions on labeled flow-metrics CSVs."""

from __future__ import annotations

import argparse
import csv
import datetime
import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
SUBMISSIONS_PATH = REPO_ROOT / "examples/miner_commit/src/commit/submissions.py"
DATA_DIR = REPO_ROOT / "volumes/storage/flowradar-challenge/data"

DEFAULT_DATASETS = [
    ("metrics", DATA_DIR / "metrics.csv"),
    ("mit", DATA_DIR / "MIT_network_flow_metrics.csv"),
    ("testvpn", DATA_DIR / "test_vpn_data_sampled.csv"),
]


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "t", "yes", "y"}:
        return True
    if text in {"0", "false", "f", "no", "n", ""}:
        return False
    raise ValueError(f"Cannot parse boolean label: {value!r}")


def load_detect_vpn():
    if not SUBMISSIONS_PATH.is_file():
        raise FileNotFoundError(f"Missing submission module: {SUBMISSIONS_PATH}")
    spec = importlib.util.spec_from_file_location("commit_submissions", SUBMISSIONS_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {SUBMISSIONS_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["commit_submissions"] = module
    spec.loader.exec_module(module)
    return module


def submission_info(module) -> dict:
    stat = SUBMISSIONS_PATH.stat()
    return {
        "path": str(SUBMISSIONS_PATH),
        "lines": sum(1 for _ in SUBMISSIONS_PATH.open(encoding="utf-8")),
        "modified": datetime.datetime.fromtimestamp(stat.st_mtime).isoformat(sep=" ", timespec="seconds"),
        "meta_threshold": getattr(module, "META_THRESHOLD", None),
        "mlp_boost_threshold": getattr(module, "MLP_BOOST_THRESHOLD", None),
    }


def read_labeled_csv(path: Path) -> tuple[list[dict[str, object]], list[bool]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "is_vpn" not in reader.fieldnames:
            raise ValueError(f"{path} must contain an 'is_vpn' label column")
        features: list[dict[str, object]] = []
        labels: list[bool] = []
        for row in reader:
            labels.append(_as_bool(row["is_vpn"]))
            features.append({k: v for k, v in row.items() if k != "is_vpn"})
        return features, labels


def confusion_counts(y_true: list[bool], y_pred: list[bool]) -> tuple[int, int, int, int]:
    tp = tn = fp = fn = 0
    for truth, pred in zip(y_true, y_pred, strict=True):
        if truth and pred:
            tp += 1
        elif not truth and not pred:
            tn += 1
        elif not truth and pred:
            fp += 1
        else:
            fn += 1
    return tp, tn, fp, fn


def scores_from_counts(tp: int, tn: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
    }


def evaluate_dataset(name: str, dataset: Path, detect_vpn) -> dict:
    features, y_true = read_labeled_csv(dataset)
    y_pred = [bool(detect_vpn(row)) for row in features]
    tp, tn, fp, fn = confusion_counts(y_true, y_pred)
    scored = scores_from_counts(tp, tn, fp, fn)
    vpn_rate = sum(y_true) / len(y_true) if y_true else 0.0
    return {
        "name": name,
        "dataset": str(dataset),
        "rows": len(y_true),
        "vpn_rate": vpn_rate,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        **scored,
    }


def print_submission_header(info: dict) -> None:
    print("Submission module")
    print(f"  path: {info['path']}")
    print(f"  lines: {info['lines']}")
    print(f"  modified: {info['modified']}")
    print(f"  META_THRESHOLD: {info['meta_threshold']}")
    print(f"  MLP_BOOST_THRESHOLD: {info['mlp_boost_threshold']}")
    print()
    print(
        "Note: line count stays ~721 because generate_submission.py rewrites "
        "numeric weights/threshold constants, not the file structure."
    )
    print()


def print_metrics(metrics: dict, *, target: float | None) -> None:
    print(f"=== {metrics['name']} ===")
    print(f"Dataset: {metrics['dataset']}")
    print(f"Rows: {metrics['rows']:,}  VPN rate: {metrics['vpn_rate']:.4f}")
    print(
        f"TP: {metrics['tp']:,}  TN: {metrics['tn']:,}  "
        f"FP: {metrics['fp']:,}  FN: {metrics['fn']:,}"
    )
    print(
        f"Precision: {metrics['precision']:.4f}  "
        f"Recall: {metrics['recall']:.4f}  "
        f"F1: {metrics['f1']:.4f}  "
        f"Accuracy: {metrics['accuracy']:.4f}"
    )
    if target is not None:
        mark = "OK" if metrics["f1"] >= target else "BELOW"
        print(f"Target F1 {target:.2f}: [{mark}]")
    print()


def print_summary(results: list[dict], *, target: float | None) -> None:
    print("Summary")
    print(f"{'dataset':<10} {'rows':>8} {'F1':>8} {'precision':>10} {'recall':>8}")
    print("-" * 48)
    for row in results:
        print(
            f"{row['name']:<10} {row['rows']:>8,} {row['f1']:>8.4f} "
            f"{row['precision']:>10.4f} {row['recall']:>8.4f}"
        )
    if target is not None:
        ok = all(r["f1"] >= target for r in results)
        print()
        print(f"All datasets >= {target:.2f}: {'YES' if ok else 'NO'}")


def resolve_datasets(explicit: list[Path] | None) -> list[tuple[str, Path]]:
    if explicit:
        resolved: list[tuple[str, Path]] = []
        for path in explicit:
            resolved.append((path.stem, path.resolve()))
        return resolved
    return [(name, path.resolve()) for name, path in DEFAULT_DATASETS]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate examples/miner_commit/src/commit/submissions.py on labeled CSVs. "
            "With no dataset argument, runs metrics, MIT, and testvpn holdout files."
        )
    )
    parser.add_argument(
        "dataset",
        nargs="*",
        type=Path,
        help="Optional CSV path(s). Default: all three holdout datasets under volumes/.../data/",
    )
    parser.add_argument(
        "--target",
        type=float,
        default=0.91,
        help="F1 target to mark OK/BELOW (default: 0.91)",
    )
    args = parser.parse_args()

    try:
        module = load_detect_vpn()
    except (FileNotFoundError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print_submission_header(submission_info(module))
    detect_vpn = module.detect_vpn

    datasets = resolve_datasets(args.dataset or None)
    results: list[dict] = []
    exit_code = 0

    for name, path in datasets:
        if not path.is_file():
            print(f"=== {name} ===")
            print(f"MISSING: {path}")
            print()
            exit_code = 1
            continue
        try:
            metrics = evaluate_dataset(name, path, detect_vpn)
        except ValueError as exc:
            print(f"=== {name} ===")
            print(f"Error: {exc}")
            print()
            exit_code = 1
            continue
        results.append(metrics)
        print_metrics(metrics, target=args.target)

    if results:
        print_summary(results, target=args.target)
        if args.target is not None and any(r["f1"] < args.target for r in results):
            exit_code = 1

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
