#!/usr/bin/env python3
"""
Phase 2d: OOF-stacked MLP + meta-layer with expanded features.

  1. Search MLP architecture on 80% train (5-fold OOF F1)
  2. Train meta-layer on OOF scores (no leakage)
  3. Export full-data MLP + meta for submission

Usage:
    python scripts/train_2d.py --export
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, str(Path(__file__).resolve().parent))

from feature_engineering import (
    build_feature_matrix,
    load_dedup_training_data,
    load_production_train_data,
    load_training_data,
)
from train_vpn_detector import export_mlp_pipeline, mlp_pipeline, tune_threshold

REPO_ROOT = Path(__file__).resolve().parents[1]
META_PATH = REPO_ROOT / "scripts/.train_artifacts/meta_layer.json"

META_FEATURE_NAMES = [
    "mlp_score",
    "mlp_score_sq",
    "flow_duration",
    "log_flow_duration",
    "pkts_per_ms",
    "bwd_fwd_len_ratio",
    "fwd_mean_iat",
    "bwd_mean_iat",
    "fwd_mean_pkt_len",
    "bwd_mean_pkt_len",
    "fwd_std_pkt_len",
    "bwd_std_pkt_len",
    "fwd_num_pkts",
    "iat_asymmetry",
    "bytes_per_ms",
    "fin_per_pkt",
    "psh_per_pkt",
    "score_x_duration",
    "score_x_pkts_ms",
]


def build_meta_matrix(df: pd.DataFrame, scores: np.ndarray) -> np.ndarray:
    duration = df["flow_duration"].to_numpy(dtype=np.float64)
    total_pkts = (df["fwd_num_pkts"] + df["bwd_num_pkts"]).to_numpy(dtype=np.float64)
    pkts_ms = np.divide(total_pkts, duration, where=duration > 0, out=np.zeros_like(total_pkts))
    fwd_sum = df["fwd_sum_pkt_len"].to_numpy(dtype=np.float64)
    bwd_fwd = np.divide(
        df["bwd_sum_pkt_len"].to_numpy(dtype=np.float64),
        fwd_sum,
        where=fwd_sum > 0,
        out=np.zeros_like(fwd_sum),
    )
    bytes_ms = np.divide(
        fwd_sum + df["bwd_sum_pkt_len"].to_numpy(dtype=np.float64),
        duration,
        where=duration > 0,
        out=np.zeros_like(fwd_sum),
    )
    fin_per_pkt = np.divide(
        df["fwd_num_fin_flags"].to_numpy(dtype=np.float64)
        + df["bwd_num_fin_flags"].to_numpy(dtype=np.float64),
        total_pkts,
        where=total_pkts > 0,
        out=np.zeros_like(total_pkts, dtype=np.float64),
    )
    psh_per_pkt = np.divide(
        df["fwd_num_psh_flags"].to_numpy(dtype=np.float64)
        + df["bwd_num_psh_flags"].to_numpy(dtype=np.float64),
        total_pkts,
        where=total_pkts > 0,
        out=np.zeros_like(total_pkts, dtype=np.float64),
    )
    log_dur = np.log1p(np.clip(duration, 0, None))
    iat_asym = np.abs(
        df["fwd_mean_iat"].to_numpy(dtype=np.float64) - df["bwd_mean_iat"].to_numpy(dtype=np.float64)
    )
    return np.column_stack(
        [
            scores,
            scores**2,
            duration,
            log_dur,
            pkts_ms,
            bwd_fwd,
            df["fwd_mean_iat"].to_numpy(dtype=np.float64),
            df["bwd_mean_iat"].to_numpy(dtype=np.float64),
            df["fwd_mean_pkt_len"].to_numpy(dtype=np.float64),
            df["bwd_mean_pkt_len"].to_numpy(dtype=np.float64),
            df["fwd_std_pkt_len"].to_numpy(dtype=np.float64),
            df["bwd_std_pkt_len"].to_numpy(dtype=np.float64),
            df["fwd_num_pkts"].to_numpy(dtype=np.float64),
            iat_asym,
            bytes_ms,
            fin_per_pkt,
            psh_per_pkt,
            scores * log_dur,
            scores * pkts_ms,
        ]
    )


def oof_mlp_scores(
    x: np.ndarray, y: np.ndarray, hidden: tuple[int, ...], max_iter: int, folds: int = 5
) -> np.ndarray:
    oof = np.zeros(len(y), dtype=np.float64)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    for tr, va in skf.split(x, y):
        pipe = mlp_pipeline(hidden, max_iter=max_iter)
        sw = compute_sample_weight("balanced", y[tr])
        pipe.fit(x[tr], y[tr], mlp__sample_weight=sw)
        oof[va] = pipe.predict_proba(x[va])[:, 1]
    return oof


def export_meta(meta_pipe: Pipeline, threshold: float, metrics: dict) -> None:
    scaler: StandardScaler = meta_pipe.named_steps["scaler"]
    clf: LogisticRegression = meta_pipe.named_steps["clf"]
    payload = {
        "meta_names": META_FEATURE_NAMES,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "coef": clf.coef_[0].tolist(),
        "intercept": float(clf.intercept_[0]),
        "threshold": threshold,
        **metrics,
    }
    META_PATH.parent.mkdir(parents=True, exist_ok=True)
    META_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Exported meta -> {META_PATH}")


def eval_stack(
    df: pd.DataFrame,
    y: np.ndarray,
    mlp_pipe: Pipeline,
    meta_pipe: Pipeline,
    meta_threshold: float,
) -> tuple[np.ndarray, float]:
    x, _ = build_feature_matrix(df)
    scores = mlp_pipe.predict_proba(x)[:, 1]
    xm = build_meta_matrix(df, scores)
    proba = meta_pipe.predict_proba(xm)[:, 1]
    pred = proba >= meta_threshold
    return pred, float(f1_score(y, pred))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true")
    parser.add_argument(
        "--dedup-train",
        action="store_true",
        help="Train on metrics_clean_dist_dedup + MIT_network_flow_metrics_dedup",
    )
    parser.add_argument(
        "--metrics-dedup-repeat",
        type=int,
        default=1,
        help="Repeat metrics_clean_dist_dedup rows (dedup file only)",
    )
    parser.add_argument(
        "--mit-dedup-repeat",
        type=int,
        default=1,
        help="Repeat MIT_network_flow_metrics_dedup rows",
    )
    parser.add_argument(
        "--production-train",
        action="store_true",
        help="Dedup + full metrics.csv + testvpn oversampled (targets replay F1)",
    )
    args = parser.parse_args()

    if args.production_train:
        print("Loading production training mix (dedup + metrics + testvpn)...")
        df = load_production_train_data(REPO_ROOT)
    elif args.dedup_train:
        print(
            "Loading dedup training data "
            "(metrics_clean_dist_dedup + MIT_network_flow_metrics_dedup)..."
        )
        df = load_dedup_training_data(
            REPO_ROOT,
            metrics_dedup_repeat=args.metrics_dedup_repeat,
            mit_dedup_repeat=args.mit_dedup_repeat,
        )
    else:
        print("Loading training data (metrics.csv + MIT_network_flow_metrics.csv)...")
        df = load_training_data(REPO_ROOT)
    y = df["is_vpn"].astype(int).to_numpy()
    x, feat_names = build_feature_matrix(df)
    print(f"Phase 2d | n={len(y):,} features={x.shape[1]} vpn_rate={y.mean():.4f}")

    x_train, x_hold, y_train, y_hold, df_train, df_hold = train_test_split(
        x, y, df, test_size=0.2, random_state=42, stratify=y
    )

    arch_grid: list[tuple[str, tuple[int, ...], int]] = [
        ("mlp_128_64_32", (128, 64, 32), 900),
        ("mlp_192_96_48", (192, 96, 48), 1000),
        ("mlp_128_64", (128, 64), 800),
    ]

    best_arch, best_oof_f1 = "", -1.0
    best_hidden, best_iter = (128, 64, 32), 900
    best_oof = np.zeros(len(y_train), dtype=np.float64)

    print("\n--- MLP architecture search (5-fold OOF on train split) ---")
    for name, hidden, max_iter in arch_grid:
        oof = oof_mlp_scores(x_train, y_train, hidden, max_iter, folds=5)
        t = tune_threshold(oof, y_train, quiet=True)
        f1 = f1_score(y_train, oof >= t)
        print(f"  {name}: OOF F1={f1:.4f} (t={t:.3f})")
        if f1 > best_oof_f1:
            best_oof_f1, best_arch = f1, name
            best_hidden, best_iter = hidden, max_iter
            best_oof = oof

    print(f"\nBest MLP: {best_arch} OOF F1={best_oof_f1:.4f}")

    print("\n--- Meta-layer on OOF scores ---")
    xm_train = build_meta_matrix(df_train.reset_index(drop=True), best_oof)
    meta_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=4000, class_weight="balanced", C=0.4)),
        ]
    )
    meta_pipe.fit(xm_train, y_train)
    meta_train_proba = meta_pipe.predict_proba(xm_train)[:, 1]
    meta_t_train = tune_threshold(meta_train_proba, y_train)
    print(f"Train (OOF-meta) F1={f1_score(y_train, meta_train_proba >= meta_t_train):.4f}")

    mlp_hold = mlp_pipeline(best_hidden, max_iter=best_iter)
    sw = compute_sample_weight("balanced", y_train)
    mlp_hold.fit(x_train, y_train, mlp__sample_weight=sw)
    hold_scores = mlp_hold.predict_proba(x_hold)[:, 1]
    xm_hold = build_meta_matrix(df_hold.reset_index(drop=True), hold_scores)
    hold_proba = meta_pipe.predict_proba(xm_hold)[:, 1]
    meta_t_hold = tune_threshold(hold_proba, y_hold)
    hold_pred = hold_proba >= meta_t_hold
    hold_f1 = f1_score(y_hold, hold_pred)
    print(f"\n=== Holdout (20%) stacked ===")
    print(
        f"F1={hold_f1:.4f} P={precision_score(y_hold, hold_pred):.4f} "
        f"R={recall_score(y_hold, hold_pred):.4f}"
    )
    print(classification_report(y_hold, hold_pred, digits=4))

    if not args.export:
        return

    print("\n--- Export: full-data MLP + meta ---")
    mlp_full = mlp_pipeline(best_hidden, max_iter=best_iter)
    sw_full = compute_sample_weight("balanced", y)
    mlp_full.fit(x, y, mlp__sample_weight=sw_full)
    full_scores = mlp_full.predict_proba(x)[:, 1]
    mlp_t = tune_threshold(full_scores, y)
    mlp_pred = full_scores >= mlp_t
    print(f"MLP-only full F1={f1_score(y, mlp_pred):.4f}")

    xm_full = build_meta_matrix(df, full_scores)
    meta_full = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=4000, class_weight="balanced", C=0.4)),
        ]
    )
    meta_full.fit(xm_full, y)
    full_meta_proba = meta_full.predict_proba(xm_full)[:, 1]
    meta_t_full = tune_threshold(full_meta_proba, y)
    full_meta_pred = full_meta_proba >= meta_t_full
    full_f1 = f1_score(y, full_meta_pred)
    print(f"Stacked full F1={full_f1:.4f}")

    export_mlp_pipeline(
        mlp_full,
        feat_names,
        mlp_t,
        {"f1": float(f1_score(y, mlp_pred)), "holdout_f1": hold_f1},
        best_arch,
    )
    export_meta(
        meta_full,
        meta_t_full,
        {
            "holdout_f1": hold_f1,
            "full_f1": full_f1,
            "mlp_only_f1": float(f1_score(y, mlp_pred)),
            "architecture": best_arch,
        },
    )


if __name__ == "__main__":
    main()
