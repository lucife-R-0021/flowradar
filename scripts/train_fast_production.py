#!/usr/bin/env python3
"""Fast production train: single MLP + meta on dedup+metrics+testvpn (no arch search)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, str(Path(__file__).resolve().parent))

from feature_engineering import build_feature_matrix, load_production_train_data
from train_2d import META_FEATURE_NAMES, build_meta_matrix, export_meta
from train_vpn_detector import export_mlp_pipeline, mlp_pipeline, tune_threshold

REPO_ROOT = Path(__file__).resolve().parents[1]
HIDDEN = (128, 64, 32)
MAX_ITER = 700


def main() -> None:
    print("Loading production training mix...")
    df = load_production_train_data(REPO_ROOT, test_oversample=100, metrics_repeat=3)  # noqa: overridden by train_balanced
    y = df["is_vpn"].astype(int).to_numpy()
    x, feat_names = build_feature_matrix(df)
    print(f"Fast train | n={len(y):,} features={x.shape[1]} vpn_rate={y.mean():.4f}")

    x_train, x_hold, y_train, y_hold, df_train, df_hold = train_test_split(
        x, y, df, test_size=0.12, random_state=42, stratify=y
    )

    pipe = mlp_pipeline(HIDDEN, max_iter=MAX_ITER)
    sw = compute_sample_weight("balanced", y_train)
    print("Training MLP...")
    pipe.fit(x_train, y_train, mlp__sample_weight=sw)
    hold_proba = pipe.predict_proba(x_hold)[:, 1]
    hold_t = tune_threshold(hold_proba, y_hold)
    hold_pred = hold_proba >= hold_t
    hold_f1 = f1_score(y_hold, hold_pred)
    print(
        f"Holdout MLP F1={hold_f1:.4f} P={precision_score(y_hold, hold_pred):.4f} "
        f"R={recall_score(y_hold, hold_pred):.4f}"
    )

    print("Training meta-layer on holdout MLP scores...")
    hold_scores = pipe.predict_proba(x_hold)[:, 1]
    xm_hold = build_meta_matrix(df_hold.reset_index(drop=True), hold_scores)
    meta_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=4000, class_weight="balanced", C=0.35)),
        ]
    )
    meta_pipe.fit(xm_hold, y_hold)
    meta_hold_p = meta_pipe.predict_proba(xm_hold)[:, 1]
    meta_t = tune_threshold(meta_hold_p, y_hold)
    meta_pred = meta_hold_p >= meta_t
    print(
        f"Holdout stacked F1={f1_score(y_hold, meta_pred):.4f} "
        f"P={precision_score(y_hold, meta_pred):.4f} "
        f"R={recall_score(y_hold, meta_pred):.4f}"
    )

    print("\nRetraining on full data...")
    sw_full = compute_sample_weight("balanced", y)
    pipe.fit(x, y, mlp__sample_weight=sw_full)
    full_scores = pipe.predict_proba(x)[:, 1]
    mlp_t = tune_threshold(full_scores, y)
    xm_full = build_meta_matrix(df, full_scores)
    meta_full = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=4000, class_weight="balanced", C=0.35)),
        ]
    )
    meta_full.fit(xm_full, y)
    meta_p = meta_full.predict_proba(xm_full)[:, 1]
    meta_t_full = tune_threshold(meta_p, y)
    full_pred = meta_p >= meta_t_full
    full_f1 = f1_score(y, full_pred)
    print(f"Full stacked F1={full_f1:.4f}")
    print(classification_report(y, full_pred, digits=4))

    export_mlp_pipeline(
        pipe,
        feat_names,
        mlp_t,
        {"f1": float(f1_score(y, full_scores >= mlp_t)), "holdout_f1": float(f1_score(y_hold, meta_pred))},
        "mlp_128_64_32",
    )
    export_meta(
        meta_full,
        meta_t_full,
        {
            "holdout_f1": float(f1_score(y_hold, meta_pred)),
            "full_f1": full_f1,
            "mlp_only_f1": float(f1_score(y, full_scores >= mlp_t)),
            "architecture": "mlp_128_64_32",
            "train_mode": "fast_production",
        },
    )
    print("Done. Run: python scripts/generate_submission.py && python scripts/tune_target_f1.py")


if __name__ == "__main__":
    main()
