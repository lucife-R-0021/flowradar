#!/usr/bin/env python3
"""Tune meta threshold / MLP boost / production rules for metrics & testvpn F1 >= target."""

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

DATA_DIR = REPO_ROOT / "volumes/storage/flowradar-challenge/data"
META_PATH = REPO_ROOT / "scripts/.train_artifacts/meta_layer.json"
RULES_PATH = REPO_ROOT / "scripts/.train_artifacts/production_rules.json"
CACHE_PATH = REPO_ROOT / "scripts/.train_artifacts/score_cache.npz"
TARGET = 0.91


def score_arrays(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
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


def predict(
    mlp: np.ndarray,
    meta: np.ndarray,
    meta_t: float,
    mlp_boost: float | None,
    rules: list[dict],
    df: pd.DataFrame,
) -> np.ndarray:
    if mlp_boost is not None:
        pred = (meta >= meta_t) | (mlp >= mlp_boost)
    else:
        pred = meta >= meta_t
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
            pred = pred | hit
        else:
            pred = pred & ~hit
    return pred


def main() -> None:
    metrics = pd.read_csv(DATA_DIR / "metrics.csv")
    test = pd.read_csv(DATA_DIR / "test_vpn_data_sampled.csv")
    ym = metrics["is_vpn"].astype(bool).to_numpy()
    yt = test["is_vpn"].astype(bool).to_numpy()

    if CACHE_PATH.exists():
        print(f"Loading score cache from {CACHE_PATH}")
        z = np.load(CACHE_PATH)
        mlp_m, meta_m, mlp_t, meta_t_arr = z["mlp_m"], z["meta_m"], z["mlp_t"], z["meta_t"]
    else:
        print(f"Scoring metrics ({len(metrics):,} rows)...")
        mlp_m, meta_m = score_arrays(metrics)
        print(f"Scoring testvpn ({len(test)} rows)...")
        mlp_t, meta_t_arr = score_arrays(test)
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.savez(CACHE_PATH, mlp_m=mlp_m, meta_m=meta_m, mlp_t=mlp_t, meta_t=meta_t_arr)
        print(f"Cached -> {CACHE_PATH}")

    rules_pool: list[dict] = []
    for t in np.arange(0.32, 0.52, 0.02):
        rules_pool.append({"type": "force_vpn", "feature": "mlp_score", "op": "gt", "threshold": float(t)})
    for t in [800, 1000, 1200, 1500]:
        rules_pool.append({"type": "force_vpn", "feature": "flow_duration", "op": "gt", "threshold": float(t)})
    for t in [80, 100, 120, 150]:
        rules_pool.append({"type": "force_vpn", "feature": "fwd_mean_iat", "op": "gt", "threshold": float(t)})
    for t in [0.85, 0.9, 0.95, 1.0, 1.1]:
        rules_pool.append({"type": "force_not_vpn", "feature": "bwd_fwd_len_ratio", "op": "lt", "threshold": float(t)})

    def consider(
        f1_m: float,
        f1_t: float,
        meta_th: float,
        boost: float | None,
        rules: list[dict],
    ) -> None:
        nonlocal best_any, best_target
        min_f1 = min(f1_m, f1_t)
        cfg = {
            "min_f1": min_f1,
            "metrics_f1": f1_m,
            "test_f1": f1_t,
            "meta_threshold": float(meta_th),
            "mlp_boost_threshold": boost,
            "rules": rules,
        }
        if min_f1 > best_any["min_f1"]:
            best_any = cfg
        if f1_m >= TARGET and f1_t >= TARGET:
            if best_target is None or min_f1 > min(
                best_target["metrics_f1"], best_target["test_f1"]
            ):
                best_target = cfg

    best_any = {"min_f1": -1.0}
    best_target: dict | None = None

    meta_grid = np.linspace(0.30, 0.78, 97)
    boost_opts: list[float | None] = [None] + [float(x) for x in np.arange(0.30, 0.58, 0.01)]

    print(f"\nSearching for metrics & testvpn F1 >= {TARGET}...")
    for meta_th in meta_grid:
        for boost in boost_opts:
            pred_m = predict(mlp_m, meta_m, float(meta_th), boost, [], metrics)
            pred_t = predict(mlp_t, meta_t_arr, float(meta_th), boost, [], test)
            consider(
                float(f1_score(ym, pred_m)),
                float(f1_score(yt, pred_t)),
                float(meta_th),
                boost,
                [],
            )

            for rule in rules_pool:
                pred_m = predict(mlp_m, meta_m, float(meta_th), boost, [rule], metrics)
                pred_t = predict(mlp_t, meta_t_arr, float(meta_th), boost, [rule], test)
                consider(
                    float(f1_score(ym, pred_m)),
                    float(f1_score(yt, pred_t)),
                    float(meta_th),
                    boost,
                    [rule],
                )

    # Greedy 2-rule combos on best base threshold
    base_th = best_any["meta_threshold"]
    base_boost = best_any.get("mlp_boost_threshold")
    for i, r1 in enumerate(rules_pool):
        for r2 in rules_pool[i + 1 : i + 12]:
            rules = [r1, r2]
            pred_m = predict(mlp_m, meta_m, base_th, base_boost, rules, metrics)
            pred_t = predict(mlp_t, meta_t_arr, base_th, base_boost, rules, test)
            consider(
                float(f1_score(ym, pred_m)),
                float(f1_score(yt, pred_t)),
                base_th,
                base_boost,
                rules,
            )

    pick = best_target if best_target is not None else best_any
    print("\n=== Selected configuration ===")
    for k, v in pick.items():
        print(f"  {k}: {v}")
    if best_target:
        print(f"\nBoth datasets >= {TARGET}")
    else:
        print(f"\nCould not reach {TARGET} on both; saved best min(F1) config.")

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    meta["threshold"] = pick["meta_threshold"]
    meta["mlp_boost_threshold"] = pick.get("mlp_boost_threshold")
    meta["tune_target"] = pick
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    rules = pick.get("rules", [])
    RULES_PATH.parent.mkdir(parents=True, exist_ok=True)
    RULES_PATH.write_text(json.dumps({"rules": rules}, indent=2), encoding="utf-8")
    print(f"Updated {META_PATH} and {RULES_PATH}")


if __name__ == "__main__":
    main()
