#!/usr/bin/env python3
"""
Offline Phase-2b trainer — larger MLPs, expanded features, F1-focused threshold tuning.

Usage:
    python scripts/train_vpn_detector.py
    python scripts/train_vpn_detector.py --export
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from feature_engineering import RAW_FEATURES, build_feature_matrix, load_training_data

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPORT_PATH = REPO_ROOT / "scripts/.train_artifacts/distilled_weights.json"
MAX_SUBMISSION_LINES = 1000


def mlp_pipeline(hidden: tuple[int, ...], max_iter: int = 800) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=hidden,
                    max_iter=max_iter,
                    random_state=42,
                    early_stopping=True,
                    validation_fraction=0.12,
                    n_iter_no_change=25,
                    learning_rate_init=0.001,
                    alpha=1e-4,
                ),
            ),
        ]
    )


def evaluate_model(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    f1 = f1_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    print(f"\n=== {name} ===")
    print(f"F1={f1:.4f}  Precision={prec:.4f}  Recall={rec:.4f}")
    print(classification_report(y_true, y_pred, digits=4))
    return {"f1": f1, "precision": prec, "recall": rec}


def cross_val_f1(pipeline: Pipeline, x: np.ndarray, y: np.ndarray, folds: int = 3) -> float:
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    scores: list[float] = []
    for train_idx, test_idx in skf.split(x, y):
        xt, xv = x[train_idx], x[test_idx]
        yt, yv = y[train_idx], y[test_idx]
        sw = compute_sample_weight("balanced", yt)
        pipeline.fit(xt, yt, mlp__sample_weight=sw)
        proba = pipeline.predict_proba(xv)[:, 1]
        threshold = tune_threshold(proba, yv, quiet=True)
        pred = proba >= threshold
        scores.append(f1_score(yv, pred))
    return float(np.mean(scores))


def tune_threshold(proba: np.ndarray, y: np.ndarray, quiet: bool = False) -> float:
    best_t, best_f1 = 0.5, 0.0
    for t in np.linspace(0.05, 0.95, 181):
        pred = proba >= t
        f1 = f1_score(y, pred)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    if not quiet:
        print(f"Best threshold: {best_t:.3f} (F1={best_f1:.4f})")
    return best_t


def estimate_submission_lines(hidden: tuple[int, ...], n_features: int) -> int:
    """Rough line budget: scaler rows + one line per weight row per layer."""
    layers = (n_features, *hidden, 1)
    weight_lines = sum(layers[i] * layers[i + 1] for i in range(len(layers) - 1))
    weight_lines //= max(layers[1], 1)
    return 80 + len(RAW_FEATURES) + 2 * n_features + weight_lines


def export_mlp_pipeline(
    pipeline: Pipeline,
    feature_names: list[str],
    decision_threshold: float,
    holdout_metrics: dict,
    architecture: str,
) -> None:
    scaler: StandardScaler = pipeline.named_steps["scaler"]
    mlp = pipeline.named_steps["mlp"]
    if not isinstance(mlp, MLPClassifier):
        raise TypeError("Export only supports MLPClassifier")

    layers: list[dict] = []
    for i, (w, b) in enumerate(zip(mlp.coefs_, mlp.intercepts_)):
        layers.append(
            {
                "weights": w.T.tolist(),
                "bias": b.tolist(),
                "activation": "relu" if i < len(mlp.coefs_) - 1 else "identity",
            }
        )

    payload = {
        "model_type": "mlp",
        "architecture": architecture,
        "feature_names": feature_names,
        "n_features": len(feature_names),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "layers": layers,
        "decision_threshold": decision_threshold,
        "holdout_metrics": holdout_metrics,
    }
    EXPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    EXPORT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nExported -> {EXPORT_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true")
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Single CSV path (default: metrics.csv + MIT combined)",
    )
    args = parser.parse_args()

    if args.data is not None:
        print(f"Loading {args.data}")
        df = pd.read_csv(args.data)
    else:
        print("Loading combined training data...")
        df = load_training_data(REPO_ROOT)
    y = df["is_vpn"].astype(int).to_numpy()
    x, feature_names = build_feature_matrix(df)
    n_feat = x.shape[1]
    print(f"Samples={len(y):,}  Features={n_feat}  VPN rate={y.mean():.4f}")

    x_train, x_hold, y_train, y_hold = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    architectures: list[tuple[str, tuple[int, ...], int]] = [
        ("mlp_128_64_32", (128, 64, 32), 700),
        ("mlp_192_96_48", (192, 96, 48), 800),
        ("mlp_256_128_64", (256, 128, 64), 900),
    ]

    results: list[tuple[str, Pipeline, float, float]] = []

    for name, hidden, max_iter in architectures:
        est_lines = estimate_submission_lines(hidden, n_feat)
        if est_lines > MAX_SUBMISSION_LINES:
            print(f"Skip {name}: est. {est_lines} lines > {MAX_SUBMISSION_LINES}")
            continue
        pipe = mlp_pipeline(hidden, max_iter=max_iter)
        cv_f1 = cross_val_f1(pipe, x_train, y_train, folds=3)
        sw = compute_sample_weight("balanced", y_train)
        pipe.fit(x_train, y_train, mlp__sample_weight=sw)
        hold_proba = pipe.predict_proba(x_hold)[:, 1]
        hold_t = tune_threshold(hold_proba, y_hold, quiet=True)
        hold_f1 = f1_score(y_hold, hold_proba >= hold_t)
        print(f"{name}: CV F1={cv_f1:.4f}  holdout F1={hold_f1:.4f}  (~{est_lines} lines)")
        results.append((name, pipe, cv_f1, hold_f1))

    if not results:
        raise SystemExit("No architecture fits line budget.")

    results.sort(key=lambda r: (r[3], r[2]), reverse=True)
    best_name, best_pipe, best_cv, best_hold = results[0]
    print(f"\nSelected: {best_name} (holdout F1={best_hold:.4f}, CV F1={best_cv:.4f})")

    sw = compute_sample_weight("balanced", y_train)
    best_pipe.fit(x_train, y_train, mlp__sample_weight=sw)
    hold_proba = best_pipe.predict_proba(x_hold)[:, 1]
    threshold = tune_threshold(hold_proba, y_hold)
    hold_metrics = evaluate_model(
        f"{best_name} holdout (tuned)", y_hold, hold_proba >= threshold
    )

    if args.export:
        print("\nRetraining on full dataset...")
        sw_full = compute_sample_weight("balanced", y)
        best_pipe.fit(x, y, mlp__sample_weight=sw_full)
        full_proba = best_pipe.predict_proba(x)[:, 1]
        threshold = tune_threshold(full_proba, y)
        full_pred = full_proba >= threshold
        evaluate_model(f"{best_name} full data", y, full_pred)
        export_mlp_pipeline(
            best_pipe, feature_names, threshold, hold_metrics, best_name
        )


if __name__ == "__main__":
    main()
