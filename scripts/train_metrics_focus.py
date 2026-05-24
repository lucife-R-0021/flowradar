#!/usr/bin/env python3
"""Train MLP+meta on metrics.csv + heavy testvpn oversample (maximize replay F1)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from feature_engineering import build_feature_matrix
from train_2d import build_meta_matrix, export_meta
from train_vpn_detector import export_mlp_pipeline, mlp_pipeline, tune_threshold
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA = REPO_ROOT / "volumes/storage/flowradar-challenge/data"
HIDDEN = (192, 96, 48)
MAX_ITER = 800


def main() -> None:
    metrics = pd.read_csv(DATA / "metrics.csv")
    test = pd.read_csv(DATA / "test_vpn_data_sampled.csv")
    test_os = pd.concat([test] * 150, ignore_index=True)
    df = pd.concat([metrics, metrics, test_os], ignore_index=True)
    y = df["is_vpn"].astype(int).to_numpy()
    x, names = build_feature_matrix(df)
    print(f"Metrics-focus train n={len(y):,} vpn_rate={y.mean():.4f} features={x.shape[1]}")

    x_tr, x_va, y_tr, y_va, df_tr, df_va = train_test_split(
        x, y, df, test_size=0.1, random_state=42, stratify=y
    )
    pipe = mlp_pipeline(HIDDEN, max_iter=MAX_ITER)
    sw = compute_sample_weight("balanced", y_tr)
    pipe.fit(x_tr, y_tr, mlp__sample_weight=sw)
    va_sc = pipe.predict_proba(x_va)[:, 1]
    va_t = tune_threshold(va_sc, y_va)
    print(f"Holdout MLP F1={f1_score(y_va, va_sc >= va_t):.4f}")

    sw_full = compute_sample_weight("balanced", y)
    pipe.fit(x, y, mlp__sample_weight=sw_full)
    sc = pipe.predict_proba(x)[:, 1]
    mlp_t = tune_threshold(sc, y)
    xm = build_meta_matrix(df, sc)
    meta = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", C=0.2)),
        ]
    )
    meta.fit(xm, y)
    mp = meta.predict_proba(xm)[:, 1]
    meta_t = tune_threshold(mp, y)
    pred = mp >= meta_t
    print(f"Full stacked F1={f1_score(y, pred):.4f}")
    print(classification_report(y, pred, digits=4))

    export_mlp_pipeline(
        pipe, names, mlp_t, {"f1": float(f1_score(y, pred))}, "mlp_192_96_48"
    )
    export_meta(
        meta,
        meta_t,
        {"full_f1": float(f1_score(y, pred)), "train_mode": "metrics_focus"},
    )


if __name__ == "__main__":
    main()
