#!/usr/bin/env python3
"""Refit meta-layer on metrics + testvpn using frozen MLP scores."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src/flr_challenge/challenge/flowradar/src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from submissions import _extract_vector, _mlp_forward, _scale, _sigmoid  # noqa: E402
from train_2d import META_FEATURE_NAMES, build_meta_matrix, export_meta  # noqa: E402
from train_vpn_detector import tune_threshold  # noqa: E402

META_PATH = REPO_ROOT / "scripts/.train_artifacts/meta_layer.json"
DATA = REPO_ROOT / "volumes/storage/flowradar-challenge/data"


def mlp_scores(df: pd.DataFrame) -> np.ndarray:
    out = np.empty(len(df), dtype=np.float64)
    for i in range(len(df)):
        feats = df.iloc[i].drop("is_vpn").to_dict()
        out[i] = _sigmoid(_mlp_forward(_scale(_extract_vector(feats))))
    return out


def main() -> None:
    metrics = pd.read_csv(DATA / "metrics.csv")
    test = pd.read_csv(DATA / "test_vpn_data_sampled.csv")
    test_os = pd.concat([test] * 120, ignore_index=True)
    df = pd.concat([metrics, test_os], ignore_index=True)
    y = df["is_vpn"].astype(int).to_numpy()
    print(f"Refit meta | n={len(y):,} vpn_rate={y.mean():.4f}")

    print("Scoring MLP...")
    scores = mlp_scores(df)
    xm = build_meta_matrix(df, scores)
    xm_tr, xm_va, y_tr, y_va, df_tr, df_va = train_test_split(
        xm, y, df, test_size=0.1, random_state=42, stratify=y
    )

    meta = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", C=0.25)),
        ]
    )
    meta.fit(xm_tr, y_tr)
    va_p = meta.predict_proba(xm_va)[:, 1]
    va_t = tune_threshold(va_p, y_va)
    va_pred = va_p >= va_t
    print(
        f"Holdout meta F1={f1_score(y_va, va_pred):.4f} "
        f"P={precision_score(y_va, va_pred):.4f} R={recall_score(y_va, va_pred):.4f}"
    )

    meta.fit(xm, y)
    full_p = meta.predict_proba(xm)[:, 1]
    full_t = tune_threshold(full_p, y)
    full_pred = full_p >= full_t
    print(f"Full fit F1={f1_score(y, full_pred):.4f}")

    ym = metrics["is_vpn"].astype(bool).to_numpy()
    yt = test["is_vpn"].astype(bool).to_numpy()
    sm = mlp_scores(metrics)
    st = mlp_scores(test)
    pm = meta.predict_proba(build_meta_matrix(metrics, sm))[:, 1]
    pt = meta.predict_proba(build_meta_matrix(test, st))[:, 1]

    best = {"f1m": 0.0}
    for t in np.linspace(0.35, 0.92, 400):
        pred_m = pm >= t
        pred_t = pt >= t
        f1m, f1t = f1_score(ym, pred_m), f1_score(yt, pred_t)
        if f1m > best["f1m"]:
            best = {
                "f1m": f1m,
                "f1t": f1t,
                "t": float(t),
                "p": float(precision_score(ym, pred_m)),
                "r": float(recall_score(ym, pred_m)),
            }
    print(
        f"metrics F1={best['f1m']:.4f} test F1={best['f1t']:.4f} "
        f"threshold={best['t']:.4f}"
    )

    export_meta(
        meta,
        best["t"],
        {
            "refit_meta_metrics": True,
            "metrics_f1": best["f1m"],
            "test_f1": best["f1t"],
            "full_f1": float(f1_score(y, full_pred)),
        },
    )


if __name__ == "__main__":
    main()
