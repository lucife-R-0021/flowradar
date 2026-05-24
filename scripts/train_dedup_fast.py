#!/usr/bin/env python3
"""Fast MLP+meta train on dedup CSVs only (~108k+ rows)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))

from feature_engineering import build_feature_matrix, load_dedup_training_data
import train_fast_production as tfp

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA = REPO_ROOT / "volumes/storage/flowradar-challenge/data"
HOLDOUT_FILES = [
    ("metrics", "metrics.csv"),
    ("mit", "MIT_network_flow_metrics.csv"),
    ("testvpn", "test_vpn_data_sampled.csv"),
]


def eval_holdout_sklearn(
    mlp_pipe,
    meta_pipe,
    meta_threshold: float,
    *,
    target: float = 0.91,
) -> dict[str, float]:
    from train_2d import META_FEATURE_NAMES, build_meta_matrix  # noqa: PLC0415

    scores: dict[str, float] = {}
    for name, fname in HOLDOUT_FILES:
        df = pd.read_csv(DATA / fname)
        y = df["is_vpn"].astype(int).to_numpy()
        x, _ = build_feature_matrix(df)
        mlp_p = mlp_pipe.predict_proba(x)[:, 1]
        xm = build_meta_matrix(df.reset_index(drop=True), mlp_p)
        meta_p = meta_pipe.predict_proba(xm)[:, 1]
        pred = meta_p >= meta_threshold
        f1 = float(f1_score(y, pred))
        scores[name] = f1
        mark = "OK" if f1 >= target else "BELOW"
        print(f"  holdout {name}: F1={f1:.4f} [{mark} {target}]")
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--metrics-dedup-repeat",
        type=int,
        default=1,
        help="Repeat metrics_clean_dist_dedup.csv in training mix",
    )
    parser.add_argument("--mit-dedup-repeat", type=int, default=1)
    parser.add_argument("--target", type=float, default=0.91)
    args = parser.parse_args()

    metrics_repeat = args.metrics_dedup_repeat
    mit_repeat = args.mit_dedup_repeat

    def loader(root=None, **_):
        return load_dedup_training_data(
            root or REPO_ROOT,
            metrics_dedup_repeat=metrics_repeat,
            mit_dedup_repeat=mit_repeat,
        )

    tfp.load_production_train_data = loader
    print(
        "Dedup-only fast train "
        f"(metrics_clean_dist_dedup×{metrics_repeat} + MIT_network_flow_metrics_dedup×{mit_repeat})\n"
    )

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.utils.class_weight import compute_sample_weight

    from train_2d import META_FEATURE_NAMES, build_meta_matrix, export_meta
    from train_vpn_detector import export_mlp_pipeline, mlp_pipeline, tune_threshold

    print("Loading dedup training data...")
    df = loader(REPO_ROOT)
    y = df["is_vpn"].astype(int).to_numpy()
    x, feat_names = build_feature_matrix(df)
    print(f"Fast train | n={len(y):,} features={x.shape[1]} vpn_rate={y.mean():.4f}")

    x_train, x_hold, y_train, y_hold, df_train, df_hold = train_test_split(
        x, y, df, test_size=0.12, random_state=42, stratify=y
    )

    pipe = mlp_pipeline(tfp.HIDDEN, max_iter=tfp.MAX_ITER)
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

    print("\nRetraining on full dedup data...")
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

    print("\nExternal holdout (NOT in training):")
    ext = eval_holdout_sklearn(pipe, meta_full, meta_t_full, target=args.target)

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
            "train_mode": "dedup_fast",
            "metrics_dedup_repeat": metrics_repeat,
            "mit_dedup_repeat": mit_repeat,
            "external_holdout_f1": ext,
        },
    )
    print("Done. Run: python scripts/generate_submission.py && python scripts/tune_dedup_val.py && python scripts/generate_submission.py")


if __name__ == "__main__":
    main()
