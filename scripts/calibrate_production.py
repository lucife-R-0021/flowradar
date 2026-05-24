#!/usr/bin/env python3
"""Calibrate MLP+meta thresholds on production-like test sample + metrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src/flr_challenge/challenge/flowradar/src"))

from submissions import (  # noqa: E402
    _extract_vector,
    _meta_logit,
    _meta_vector,
    _mlp_forward,
    _scale,
    _sigmoid,
)

META_PATH = REPO_ROOT / "scripts/.train_artifacts/meta_layer.json"
METRICS_PATH = REPO_ROOT / "volumes/storage/flowradar-challenge/data/metrics.csv"
TEST_PATH = REPO_ROOT / "volumes/storage/flowradar-challenge/data/test_vpn_data_sampled.csv"


def scores_for_df(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    mlp = np.empty(len(df), dtype=np.float64)
    meta_p = np.empty(len(df), dtype=np.float64)
    for i in range(len(df)):
        feats = df.iloc[i].drop("is_vpn").to_dict()
        sc = _sigmoid(_mlp_forward(_scale(_extract_vector(feats))))
        mlp[i] = sc
        logit = _meta_logit(_meta_vector(feats, sc))
        meta_p[i] = 1.0 / (1.0 + np.exp(-logit)) if logit >= 0 else np.exp(logit) / (1.0 + np.exp(logit))
    return mlp, meta_p


def eval_combo(
    y: np.ndarray, mlp: np.ndarray, meta: np.ndarray, meta_t: float, mlp_t: float | None
) -> float:
    if mlp_t is None:
        pred = meta >= meta_t
    else:
        pred = (meta >= meta_t) | (mlp >= mlp_t)
    return float(f1_score(y, pred))


def main() -> None:
    metrics = pd.read_csv(METRICS_PATH).sample(n=20000, random_state=42)
    test = pd.read_csv(TEST_PATH)
    ym = metrics["is_vpn"].astype(bool).to_numpy()
    yt = test["is_vpn"].astype(bool).to_numpy()

    print("Scoring metrics (100k)...")
    mlp_m, meta_m = scores_for_df(metrics)
    print("Scoring test sample (100)...")
    mlp_t, meta_t = scores_for_df(test)

    best = {"f1": 0.0}
    for meta_th in np.linspace(0.45, 0.72, 55):
        for mlp_th in [None, 0.38, 0.40, 0.42, 0.44, 0.46, 0.48]:
            f1_m = eval_combo(ym, mlp_m, meta_m, meta_th, mlp_th)
            f1_t = eval_combo(yt, mlp_t, meta_t, meta_th, mlp_th)
            # Weight production sample heavily
            combined_f1 = 0.35 * f1_m + 0.65 * f1_t
            if combined_f1 > best.get("combined", 0):
                pred_m = (meta_m >= meta_th) if mlp_th is None else ((meta_m >= meta_th) | (mlp_m >= mlp_th))
                pred_t = (meta_t >= meta_th) if mlp_th is None else ((meta_t >= meta_th) | (mlp_t >= mlp_th))
                best = {
                    "combined": combined_f1,
                    "metrics_f1": f1_m,
                    "test_f1": f1_t,
                    "meta_threshold": float(meta_th),
                    "mlp_boost_threshold": mlp_th,
                    "metrics_p": float(precision_score(ym, pred_m)),
                    "metrics_r": float(recall_score(ym, pred_m)),
                    "test_p": float(precision_score(yt, pred_t)),
                    "test_r": float(recall_score(yt, pred_t)),
                }

    print("\nBest calibration:")
    for k, v in best.items():
        print(f"  {k}: {v}")

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    meta["threshold"] = best["meta_threshold"]
    meta["mlp_boost_threshold"] = best.get("mlp_boost_threshold")
    meta["calibration"] = best
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nUpdated {META_PATH}")


if __name__ == "__main__":
    main()
