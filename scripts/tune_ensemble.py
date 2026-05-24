#!/usr/bin/env python3
"""Phase 2c: MLP + greedy rule overlay search."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src/flr_challenge/challenge/flowradar/src"))

from submissions import DECISION_THRESHOLD, _extract_vector, _mlp_forward, _scale  # noqa: E402

DATA_PATH = REPO_ROOT / "volumes/storage/flowradar-challenge/data/metrics.csv"
RULES_PATH = REPO_ROOT / "scripts/.train_artifacts/ensemble_rules.json"
RAW = [
    "flow_duration", "fwd_num_pkts", "bwd_num_pkts", "fwd_sum_pkt_len", "bwd_sum_pkt_len",
    "fwd_mean_iat", "bwd_mean_iat", "fwd_mean_pkt_len", "bwd_mean_pkt_len",
]


def precompute(df: pd.DataFrame) -> dict:
    n = len(df)
    scores = np.empty(n, dtype=np.float64)
    for i in range(n):
        feats = df.iloc[i].drop("is_vpn").to_dict()
        scores[i] = _mlp_forward(_scale(_extract_vector(feats)))
    duration = df["flow_duration"].to_numpy(dtype=np.float64)
    total_pkts = (df["fwd_num_pkts"] + df["bwd_num_pkts"]).to_numpy(dtype=np.float64)
    pkts_ms = np.divide(total_pkts, duration, where=duration > 0, out=np.zeros_like(total_pkts))
    fwd_sum = df["fwd_sum_pkt_len"].to_numpy(dtype=np.float64)
    bwd_fwd = np.divide(
        df["bwd_sum_pkt_len"].to_numpy(dtype=np.float64),
        fwd_sum,
        where=fwd_sum > 0,
        out=np.zeros_like(fwd_sum),
    )
    return {
        "scores": scores,
        "duration": duration,
        "pkts_ms": pkts_ms,
        "bwd_fwd": bwd_fwd,
        "fwd_mean_iat": df["fwd_mean_iat"].to_numpy(dtype=np.float64),
        "bwd_mean_pkt_len": df["bwd_mean_pkt_len"].to_numpy(dtype=np.float64),
        "fwd_num_pkts": df["fwd_num_pkts"].to_numpy(dtype=np.float64),
        "fwd_std_pkt_len": df["fwd_std_pkt_len"].to_numpy(dtype=np.float64),
        "bwd_std_pkt_len": df["bwd_std_pkt_len"].to_numpy(dtype=np.float64),
    }


def feat_array(name: str, cache: dict, df: pd.DataFrame) -> np.ndarray:
    if name == "pkts_per_ms":
        return cache["pkts_ms"]
    if name == "bwd_fwd_len_ratio":
        return cache["bwd_fwd"]
    if name in cache:
        return cache[name]
    if name in df.columns:
        return df[name].to_numpy(dtype=np.float64)
    raise KeyError(name)


def rule_mask(rule: dict, cache: dict, df: pd.DataFrame) -> np.ndarray:
    arr = feat_array(rule["feature"], cache, df)
    t = rule["threshold"]
    return arr > t if rule["op"] == "gt" else arr < t


def predict(cache: dict, rules: list[dict], df: pd.DataFrame) -> np.ndarray:
    pred = cache["scores"] >= DECISION_THRESHOLD
    for rule in rules:
        m = rule_mask(rule, cache, df)
        if rule["type"] == "force_vpn":
            pred = pred | m
        else:
            pred = pred & ~m
    return pred


def build_candidates(y: np.ndarray, cache: dict, df: pd.DataFrame) -> list[dict]:
    base = predict(cache, [], df)
    out: list[dict] = []
    cache["flow_duration"] = cache["duration"]
    cache["fwd_mean_pkt_len"] = df["fwd_mean_pkt_len"].to_numpy(dtype=np.float64)
    grids = [
        ("flow_duration", cache["flow_duration"], list(range(400, 3200, 200))),
        ("pkts_per_ms", cache["pkts_ms"], [0.008, 0.01, 0.012, 0.015, 0.018, 0.02, 0.025, 0.03, 0.04, 0.05]),
        ("bwd_fwd_len_ratio", cache["bwd_fwd"], [0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2, 1.3]),
        ("fwd_mean_iat", cache["fwd_mean_iat"], list(range(40, 260, 20))),
        ("bwd_mean_iat", df["bwd_mean_iat"].to_numpy(dtype=np.float64), list(range(100, 280, 20))),
        ("bwd_mean_pkt_len", cache["bwd_mean_pkt_len"], list(range(380, 520, 15))),
        ("fwd_mean_pkt_len", cache["fwd_mean_pkt_len"], list(range(260, 340, 10))),
        ("fwd_num_pkts", cache["fwd_num_pkts"], list(range(8, 15))),
        ("fwd_std_pkt_len", cache["fwd_std_pkt_len"], list(range(350, 550, 25))),
        ("bwd_std_pkt_len", cache["bwd_std_pkt_len"], list(range(700, 950, 25))),
    ]
    for feat, arr, thresholds in grids:
        for t in thresholds:
            for op in ("gt", "lt"):
                m = arr > t if op == "gt" else arr < t
                c = int(m.sum())
                if c < 300 or c > len(y) - 300:
                    continue
                vr = float(y[m].mean())
                if op == "gt" and vr > 0.42:
                    out.append({"type": "force_vpn", "feature": feat, "op": op, "threshold": float(t)})
                if op == "lt" and vr < 0.16:
                    out.append({"type": "force_not_vpn", "feature": feat, "op": op, "threshold": float(t)})
    return out


def greedy(
    y: np.ndarray, cache: dict, df: pd.DataFrame, candidates: list[dict], max_rules: int = 18
) -> list[dict]:
    print(f"MLP-only F1: {f1_score(y, predict(cache, [], df)):.4f}")
    selected: list[dict] = []
    best_f1 = f1_score(y, predict(cache, [], df))
    pool = candidates[:]
    for step in range(max_rules):
        pick, pick_f1 = None, best_f1
        for rule in pool:
            f1 = f1_score(y, predict(cache, selected + [rule], df))
            if f1 > pick_f1:
                pick_f1, pick = f1, rule
        if pick is None:
            break
        selected.append(pick)
        pool.remove(pick)
        best_f1 = pick_f1
        print(f"  rule {step + 1}: {pick['type']} {pick['feature']} {pick['op']} {pick['threshold']:.4g} -> F1={best_f1:.4f}")
    return selected


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    y = df["is_vpn"].astype(bool).to_numpy()
    print("Precomputing MLP scores...")
    cache = precompute(df)
    cache["fwd_mean_pkt_len"] = df["fwd_mean_pkt_len"].to_numpy(dtype=np.float64)
    candidates = build_candidates(y, cache, df)
    print(f"Candidates: {len(candidates)}")
    rules = greedy(y, cache, df, candidates)
    ens_f1 = float(f1_score(y, predict(cache, rules, df)))
    base_f1 = float(f1_score(y, predict(cache, [], df)))
    payload = {"rules": rules, "base_f1": base_f1, "ensemble_f1": ens_f1}
    RULES_PATH.parent.mkdir(parents=True, exist_ok=True)
    RULES_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {RULES_PATH}  base={base_f1:.4f} ensemble={ens_f1:.4f}")


if __name__ == "__main__":
    main()
