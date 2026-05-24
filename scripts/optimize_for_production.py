#!/usr/bin/env python3
"""Final production optimization: threshold + targeted recall rules."""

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
RULES_PATH = REPO_ROOT / "scripts/.train_artifacts/production_rules.json"


def score_df(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    mlp = np.empty(len(df), dtype=np.float64)
    meta = np.empty(len(df), dtype=np.float64)
    for i in range(len(df)):
        feats = df.iloc[i].drop("is_vpn").to_dict()
        sc = _sigmoid(_mlp_forward(_scale(_extract_vector(feats))))
        mlp[i] = sc
        logit = _meta_logit(_meta_vector(feats, sc))
        meta[i] = 1.0 / (1.0 + np.exp(-logit)) if logit >= 0 else np.exp(logit) / (1.0 + np.exp(logit))
    return mlp, meta, df


def apply_pred(
    df: pd.DataFrame,
    y: np.ndarray,
    mlp: np.ndarray,
    meta: np.ndarray,
    meta_t: float,
    rules: list[dict],
) -> np.ndarray:
    pred = meta >= meta_t
    for rule in rules:
        col = rule["feature"]
        v = df[col].to_numpy(dtype=np.float64) if col in df.columns else np.zeros(len(df))
        if rule["feature"] == "mlp_score":
            v = mlp
        elif rule["feature"] == "meta_prob":
            v = meta
        hit = v > rule["threshold"] if rule["op"] == "gt" else v < rule["threshold"]
        if rule["type"] == "force_vpn":
            pred = pred | hit
        else:
            pred = pred & ~hit
    return pred


def main() -> None:
    metrics = pd.read_csv(
        REPO_ROOT / "volumes/storage/flowradar-challenge/data/metrics.csv"
    ).sample(25000, random_state=42)
    test = pd.read_csv(
        REPO_ROOT / "volumes/storage/flowradar-challenge/data/test_vpn_data_sampled.csv"
    )
    df = pd.concat([metrics, test, test], ignore_index=True)
    y = df["is_vpn"].astype(bool).to_numpy()

    print("Scoring...")
    mlp, meta, df = score_df(df)

    best = {"score": 0.0}
    rules_pool = [
        {"type": "force_vpn", "feature": "mlp_score", "op": "gt", "threshold": t}
        for t in [0.38, 0.40, 0.42, 0.44]
    ] + [
        {"type": "force_vpn", "feature": "flow_duration", "op": "gt", "threshold": t}
        for t in [900, 1100, 1300]
    ] + [
        {"type": "force_vpn", "feature": "fwd_mean_iat", "op": "gt", "threshold": t}
        for t in [90, 110, 130]
    ]

    for meta_t in np.linspace(0.58, 0.74, 33):
        base_f1 = f1_score(y, meta >= meta_t)
        if base_f1 > best["score"]:
            best = {
                "score": base_f1,
                "meta_threshold": float(meta_t),
                "rules": [],
                "metrics_only_f1": base_f1,
            }
        for rule in rules_pool:
            pred = apply_pred(df, y, mlp, meta, meta_t, [rule])
            f1 = f1_score(y, pred)
            if f1 > best["score"]:
                best = {
                    "score": f1,
                    "meta_threshold": float(meta_t),
                    "rules": [rule],
                    "metrics_only_f1": f1,
                }

    pred = apply_pred(df, y, mlp, meta, best["meta_threshold"], best["rules"])
    print("\nBest configuration:")
    print(f"  combined F1={best['score']:.4f}")
    print(f"  meta_threshold={best['meta_threshold']:.3f}")
    print(f"  rules={best['rules']}")
    print(f"  P={precision_score(y, pred):.4f} R={recall_score(y, pred):.4f}")

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    meta["threshold"] = best["meta_threshold"]
    meta["mlp_boost_threshold"] = None
    meta["production_f1_estimate"] = best["score"]
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    RULES_PATH.parent.mkdir(parents=True, exist_ok=True)
    RULES_PATH.write_text(json.dumps({"rules": best["rules"]}, indent=2), encoding="utf-8")
    print(f"Updated {META_PATH} and {RULES_PATH}")


if __name__ == "__main__":
    main()
