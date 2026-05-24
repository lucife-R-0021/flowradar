#!/usr/bin/env python3
"""Refit meta-layer on full dedup train only (frozen MLP from submissions)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src/flr_challenge/challenge/flowradar/src"))

from feature_engineering import load_dedup_training_data  # noqa: E402
from submissions import _extract_vector, _mlp_forward, _scale, _sigmoid  # noqa: E402
from train_2d import build_meta_matrix, export_meta  # noqa: E402
from train_vpn_detector import tune_threshold  # noqa: E402


def mlp_scores(df: pd.DataFrame) -> np.ndarray:
    out = np.empty(len(df), dtype=np.float64)
    for i in range(len(df)):
        feats = df.iloc[i].drop("is_vpn").to_dict()
        out[i] = _sigmoid(_mlp_forward(_scale(_extract_vector(feats))))
    return out


def main() -> None:
    df = load_dedup_training_data(REPO_ROOT)
    y = df["is_vpn"].astype(int).to_numpy()
    print(f"Refit meta on dedup only: n={len(y):,}")
    scores = mlp_scores(df)
    xm = build_meta_matrix(df, scores)

    xm_tr, xm_va, y_tr, y_va = train_test_split(
        xm, y, test_size=0.15, random_state=42, stratify=y
    )
    meta = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", C=0.3)),
        ]
    )
    meta.fit(xm_tr, y_tr)
    va_p = meta.predict_proba(xm_va)[:, 1]
    va_t = tune_threshold(va_p, y_va)
    print(f"Dedup-val meta F1={f1_score(y_va, va_p >= va_t):.4f}")

    meta.fit(xm, y)
    full_p = meta.predict_proba(xm)[:, 1]
    full_t = tune_threshold(full_p, y)
    print(f"Dedup-full meta F1={f1_score(y, full_p >= full_t):.4f}")

    export_meta(
        meta,
        full_t,
        {"refit_dedup_only": True, "dedup_full_f1": float(f1_score(y, full_p >= full_t))},
    )


if __name__ == "__main__":
    main()
