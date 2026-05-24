#!/usr/bin/env python3
"""Tune threshold to maximize min(metrics_F1, MIT_F1) with both >= 0.9 if possible."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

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
DATA = REPO_ROOT / "volumes/storage/flowradar-challenge/data"
TARGET = 0.9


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


def main() -> None:
    metrics = pd.read_csv(DATA / "metrics.csv")
    mit = pd.read_csv(DATA / "MIT_network_flow_metrics.csv")
    ym = metrics["is_vpn"].astype(bool).to_numpy()
    ymit = mit["is_vpn"].astype(bool).to_numpy()

    print("Scoring metrics...")
    mlp_m, meta_m = score_df(metrics)
    print("Scoring MIT...")
    mlp_i, meta_i = score_df(mit)

    best_any = {"min_f1": -1.0}
    best_both: dict | None = None

    for th in np.linspace(0.40, 0.85, 91):
        for boost in [None] + [float(x) for x in np.arange(0.35, 0.55, 0.02)]:
            pm = (meta_m >= th) if boost is None else ((meta_m >= th) | (mlp_m >= boost))
            pi = (meta_i >= th) if boost is None else ((meta_i >= th) | (mlp_i >= boost))
            f1_m = float(f1_score(ym, pm))
            f1_i = float(f1_score(ymit, pi))
            mn = min(f1_m, f1_i)
            cfg = {
                "min_f1": mn,
                "metrics_f1": f1_m,
                "mit_f1": f1_i,
                "meta_threshold": float(th),
                "mlp_boost_threshold": boost,
            }
            if mn > best_any["min_f1"]:
                best_any = cfg
            if f1_m >= TARGET and f1_i >= TARGET:
                if best_both is None or mn > best_both["min_f1"]:
                    best_both = cfg

    pick = best_both if best_both else best_any
    print("\n=== Selected ===")
    for k, v in pick.items():
        print(f"  {k}: {v}")

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    meta["threshold"] = pick["meta_threshold"]
    meta["mlp_boost_threshold"] = pick.get("mlp_boost_threshold")
    meta["balanced_tune"] = pick
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    RULES_PATH.write_text(json.dumps({"rules": []}, indent=2), encoding="utf-8")
    print(f"Updated {META_PATH}")


if __name__ == "__main__":
    main()
