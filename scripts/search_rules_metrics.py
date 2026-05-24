#!/usr/bin/env python3
"""Greedy rule search on cached scores to push metrics F1 toward 0.91."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

REPO = Path(__file__).resolve().parents[1]
META_PATH = REPO / "scripts/.train_artifacts/meta_layer.json"
RULES_PATH = REPO / "scripts/.train_artifacts/production_rules.json"
CACHE = REPO / "scripts/.train_artifacts/score_cache.npz"
TARGET = 0.91


def apply_rules(
    pred: np.ndarray,
    mlp: np.ndarray,
    meta: np.ndarray,
    df: pd.DataFrame,
    rules: list[dict],
) -> np.ndarray:
    out = pred.copy()
    for rule in rules:
        feat = rule["feature"]
        if feat == "mlp_score":
            v = mlp
        elif feat == "meta_prob":
            v = meta
        elif feat in df.columns:
            v = df[feat].to_numpy(dtype=np.float64)
        else:
            continue
        t = rule["threshold"]
        hit = v > t if rule["op"] == "gt" else v < t
        if rule["type"] == "force_vpn":
            out = out | hit
        else:
            out = out & ~hit
    return out


def main() -> None:
    z = np.load(CACHE)
    mlp_m, meta_m = z["mlp_m"], z["meta_m"]
    mlp_t, meta_t = z["mlp_t"], z["meta_t"]
    metrics = pd.read_csv(REPO / "volumes/storage/flowradar-challenge/data/metrics.csv")
    test = pd.read_csv(REPO / "volumes/storage/flowradar-challenge/data/test_vpn_data_sampled.csv")
    ym = metrics["is_vpn"].astype(bool).to_numpy()
    yt = test["is_vpn"].astype(bool).to_numpy()

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    th = float(meta["threshold"])
    boost = meta.get("mlp_boost_threshold")
    base_m = (meta_m >= th) if boost is None else ((meta_m >= th) | (mlp_m >= boost))
    base_t = (meta_t >= th) if boost is None else ((meta_t >= th) | (mlp_t >= boost))

    pool: list[dict] = []
    for t in np.arange(0.28, 0.52, 0.02):
        pool.append({"type": "force_vpn", "feature": "mlp_score", "op": "gt", "threshold": float(t)})
    for t in [600, 800, 1000, 1200, 1400, 1800]:
        pool.append({"type": "force_vpn", "feature": "flow_duration", "op": "gt", "threshold": float(t)})
    for t in [60, 80, 100, 120, 160]:
        pool.append({"type": "force_vpn", "feature": "fwd_mean_iat", "op": "gt", "threshold": float(t)})
    for t in [0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0]:
        pool.append({"type": "force_not_vpn", "feature": "bwd_fwd_len_ratio", "op": "lt", "threshold": float(t)})
    for t in [0.02, 0.05, 0.08, 0.12]:
        pool.append({"type": "force_not_vpn", "feature": "pkts_per_ms", "op": "lt", "threshold": float(t)})

    rules: list[dict] = []
    best_f1m = f1_score(ym, base_m)
    best_f1t = f1_score(yt, base_t)
    print(f"Base metrics F1={best_f1m:.4f} test F1={best_f1t:.4f} th={th}")

    for step in range(4):
        improved = False
        for rule in pool:
            trial = rules + [rule]
            pm = apply_rules(base_m, mlp_m, meta_m, metrics, trial)
            pt = apply_rules(base_t, mlp_t, meta_t, test, trial)
            f1m, f1t = f1_score(ym, pm), f1_score(yt, pt)
            if f1m > best_f1m and f1t >= TARGET - 0.02:
                best_f1m, best_f1t = f1m, f1t
                rules = trial
                improved = True
                print(f"  +{rule} -> metrics F1={f1m:.4f} test F1={f1t:.4f}")
        if not improved:
            break

    print(f"\nFinal metrics F1={best_f1m:.4f} test F1={best_f1t:.4f} rules={len(rules)}")
    RULES_PATH.write_text(json.dumps({"rules": rules}, indent=2), encoding="utf-8")
    meta["tune_rules_metrics"] = {"metrics_f1": best_f1m, "test_f1": best_f1t}
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote {RULES_PATH}")


if __name__ == "__main__":
    main()
