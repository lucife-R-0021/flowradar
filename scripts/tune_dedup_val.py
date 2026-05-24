#!/usr/bin/env python3
"""Tune threshold on dedup validation split only (no holdout test CSVs)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src/flr_challenge/challenge/flowradar/src"))

from feature_engineering import load_dedup_training_data  # noqa: E402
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


def score_df(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    n = len(df)
    mlp = np.empty(n, dtype=np.float64)
    meta = np.empty(n, dtype=np.float64)
    for i in range(n):
        feats = df.iloc[i].drop("is_vpn").to_dict()
        sc = _sigmoid(_mlp_forward(_scale(_extract_vector(feats))))
        mlp[i] = sc
        logit = _meta_logit(_meta_vector(feats, sc))
        meta[i] = 1.0 / (1.0 + np.exp(-logit)) if logit >= 0 else np.exp(logit) / (1.0 + np.exp(logit))
    return mlp, meta


def predict(mlp: np.ndarray, meta: np.ndarray, th: float, boost: float | None) -> np.ndarray:
    if boost is None:
        return meta >= th
    return (meta >= th) | (mlp >= boost)


def main() -> None:
    df = load_dedup_training_data(REPO_ROOT)
    _, val = train_test_split(df, test_size=0.15, random_state=42, stratify=df["is_vpn"])
    y = val["is_vpn"].astype(bool).to_numpy()
    print(f"Dedup val tuning: {len(val):,} rows (15% holdout from dedup train files only)")
    mlp_v, meta_v = score_df(val)

    best = {"val_f1": -1.0}
    for th in np.linspace(0.30, 0.92, 125):
        for boost in [None] + [float(x) for x in np.arange(0.28, 0.58, 0.01)]:
            p = predict(mlp_v, meta_v, float(th), boost)
            f1 = float(f1_score(y, p))
            if f1 > best["val_f1"]:
                best = {
                    "val_f1": f1,
                    "meta_threshold": float(th),
                    "mlp_boost_threshold": boost,
                }
    print(f"Best dedup-val F1={best['val_f1']:.4f} th={best['meta_threshold']:.4f} boost={best.get('mlp_boost_threshold')}")

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    meta["threshold"] = best["meta_threshold"]
    meta["mlp_boost_threshold"] = best.get("mlp_boost_threshold")
    meta["dedup_val_tune"] = best
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    RULES_PATH.write_text(json.dumps({"rules": []}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
