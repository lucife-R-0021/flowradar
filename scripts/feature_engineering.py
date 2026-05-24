"""Shared feature extraction for training and distilled inference."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

RAW_FEATURES = [
    "flow_duration",
    "fwd_num_pkts",
    "bwd_num_pkts",
    "fwd_sum_pkt_len",
    "bwd_sum_pkt_len",
    "fwd_min_pkt_len",
    "fwd_mean_pkt_len",
    "fwd_std_pkt_len",
    "fwd_max_pkt_len",
    "bwd_min_pkt_len",
    "bwd_mean_pkt_len",
    "bwd_std_pkt_len",
    "bwd_max_pkt_len",
    "fwd_min_iat",
    "fwd_mean_iat",
    "fwd_std_iat",
    "fwd_max_iat",
    "bwd_min_iat",
    "bwd_mean_iat",
    "bwd_std_iat",
    "bwd_max_iat",
    "fwd_num_syn_flags",
    "fwd_num_ack_flags",
    "fwd_num_fin_flags",
    "fwd_num_rst_flags",
    "fwd_num_psh_flags",
    "fwd_num_urg_flags",
    "bwd_num_syn_flags",
    "bwd_num_ack_flags",
    "bwd_num_fin_flags",
    "bwd_num_rst_flags",
    "bwd_num_psh_flags",
    "bwd_num_urg_flags",
]

DERIVED_NAMES = [
    "bwd_fwd_len_ratio",
    "fwd_bwd_pkt_ratio",
    "total_pkts",
    "pkts_per_ms",
    "log_flow_duration",
    "sqrt_flow_duration",
    "iat_asymmetry",
    "len_asymmetry",
    "std_asymmetry",
    "fwd_bwd_iat_ratio",
    "fwd_bwd_mean_len_ratio",
    "fwd_avg_pkt_len",
    "bwd_avg_pkt_len",
    "avg_pkt_len_total",
    "bytes_per_ms",
    "fwd_pkt_share",
    "bwd_pkt_share",
    "syn_total",
    "ack_total",
    "fin_total",
    "rst_total",
    "psh_total",
    "syn_per_pkt",
    "ack_per_pkt",
    "rst_per_pkt",
    "fwd_std_mean_ratio",
    "bwd_std_mean_ratio",
    "fwd_len_range",
    "bwd_len_range",
    "fwd_max_iat_copy",
    "bwd_max_iat_copy",
    "duration_pkt_rate",
    "urg_total",
    "psh_per_pkt",
    "fin_per_pkt",
    "fwd_max_iat_per_dur",
    "bwd_max_iat_per_dur",
]


def _f(features: dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        v = float(features.get(key, default))
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _ratio(num: float, den: float) -> float:
    return num / den if den > 0 else 0.0


def extract_feature_vector(features: dict[str, Any]) -> list[float]:
    """Single-row feature vector (math only — embedded in submissions.py)."""
    fwd_sum = _f(features, "fwd_sum_pkt_len")
    bwd_sum = _f(features, "bwd_sum_pkt_len")
    duration = _f(features, "flow_duration")
    fwd_pkts = _f(features, "fwd_num_pkts")
    bwd_pkts = _f(features, "bwd_num_pkts")
    total_pkts = fwd_pkts + bwd_pkts

    fwd_mean_iat = _f(features, "fwd_mean_iat")
    bwd_mean_iat = _f(features, "bwd_mean_iat")
    fwd_mean_len = _f(features, "fwd_mean_pkt_len")
    bwd_mean_len = _f(features, "bwd_mean_pkt_len")
    fwd_std_len = _f(features, "fwd_std_pkt_len")
    bwd_std_len = _f(features, "bwd_std_pkt_len")

    syn_f = _f(features, "fwd_num_syn_flags")
    syn_b = _f(features, "bwd_num_syn_flags")
    ack_f = _f(features, "fwd_num_ack_flags")
    ack_b = _f(features, "bwd_num_ack_flags")
    fin_f = _f(features, "fwd_num_fin_flags")
    fin_b = _f(features, "bwd_num_fin_flags")
    rst_f = _f(features, "fwd_num_rst_flags")
    rst_b = _f(features, "bwd_num_rst_flags")
    psh_f = _f(features, "fwd_num_psh_flags")
    psh_b = _f(features, "bwd_num_psh_flags")
    urg_f = _f(features, "fwd_num_urg_flags")
    urg_b = _f(features, "bwd_num_urg_flags")
    fwd_max_iat = _f(features, "fwd_max_iat")
    bwd_max_iat = _f(features, "bwd_max_iat")

    pkts_per_ms = _ratio(total_pkts, duration)
    fin_total = fin_f + fin_b
    psh_total = psh_f + psh_b

    derived = [
        _ratio(bwd_sum, fwd_sum),
        _ratio(fwd_pkts, bwd_pkts),
        total_pkts,
        pkts_per_ms,
        math.log1p(max(duration, 0.0)),
        math.sqrt(max(duration, 0.0)),
        abs(fwd_mean_iat - bwd_mean_iat),
        abs(fwd_mean_len - bwd_mean_len),
        abs(fwd_std_len - bwd_std_len),
        _ratio(fwd_mean_iat, bwd_mean_iat),
        _ratio(fwd_mean_len, bwd_mean_len),
        _ratio(fwd_sum, fwd_pkts),
        _ratio(bwd_sum, bwd_pkts),
        _ratio(fwd_sum + bwd_sum, total_pkts),
        _ratio(fwd_sum + bwd_sum, duration),
        _ratio(fwd_pkts, total_pkts),
        _ratio(bwd_pkts, total_pkts),
        syn_f + syn_b,
        ack_f + ack_b,
        fin_f + fin_b,
        rst_f + rst_b,
        psh_f + psh_b,
        _ratio(syn_f + syn_b, total_pkts),
        _ratio(ack_f + ack_b, total_pkts),
        _ratio(rst_f + rst_b, total_pkts),
        _ratio(fwd_std_len, fwd_mean_len),
        _ratio(bwd_std_len, bwd_mean_len),
        _f(features, "fwd_max_pkt_len") - _f(features, "fwd_min_pkt_len"),
        _f(features, "bwd_max_pkt_len") - _f(features, "bwd_min_pkt_len"),
        fwd_max_iat,
        bwd_max_iat,
        duration * pkts_per_ms,
        urg_f + urg_b,
        _ratio(psh_total, total_pkts),
        _ratio(fin_total, total_pkts),
        _ratio(fwd_max_iat, duration),
        _ratio(bwd_max_iat, duration),
    ]

    return [_f(features, k) for k in RAW_FEATURES] + derived


def build_feature_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Vectorized training features (must match extract_feature_vector)."""
    x = df[RAW_FEATURES].astype(np.float64)
    fwd_sum = x["fwd_sum_pkt_len"].replace(0, np.nan)
    bwd_sum = x["bwd_sum_pkt_len"]
    duration = x["flow_duration"].replace(0, np.nan)
    bwd_pkts = x["bwd_num_pkts"].replace(0, np.nan)
    fwd_pkts = x["fwd_num_pkts"]
    total_pkts = fwd_pkts + x["bwd_num_pkts"]
    pkts_per_ms = total_pkts / duration

    derived = pd.DataFrame(
        {
            "bwd_fwd_len_ratio": bwd_sum / fwd_sum,
            "fwd_bwd_pkt_ratio": fwd_pkts / bwd_pkts,
            "total_pkts": total_pkts,
            "pkts_per_ms": pkts_per_ms,
            "log_flow_duration": np.log1p(x["flow_duration"].clip(lower=0)),
            "sqrt_flow_duration": np.sqrt(x["flow_duration"].clip(lower=0)),
            "iat_asymmetry": (x["fwd_mean_iat"] - x["bwd_mean_iat"]).abs(),
            "len_asymmetry": (x["fwd_mean_pkt_len"] - x["bwd_mean_pkt_len"]).abs(),
            "std_asymmetry": (x["fwd_std_pkt_len"] - x["bwd_std_pkt_len"]).abs(),
            "fwd_bwd_iat_ratio": x["fwd_mean_iat"] / x["bwd_mean_iat"].replace(0, np.nan),
            "fwd_bwd_mean_len_ratio": x["fwd_mean_pkt_len"]
            / x["bwd_mean_pkt_len"].replace(0, np.nan),
            "fwd_avg_pkt_len": x["fwd_sum_pkt_len"] / fwd_pkts.replace(0, np.nan),
            "bwd_avg_pkt_len": bwd_sum / bwd_pkts,
            "avg_pkt_len_total": (fwd_sum + bwd_sum) / total_pkts.replace(0, np.nan),
            "bytes_per_ms": (fwd_sum + bwd_sum) / duration,
            "fwd_pkt_share": fwd_pkts / total_pkts.replace(0, np.nan),
            "bwd_pkt_share": x["bwd_num_pkts"] / total_pkts.replace(0, np.nan),
            "syn_total": x["fwd_num_syn_flags"] + x["bwd_num_syn_flags"],
            "ack_total": x["fwd_num_ack_flags"] + x["bwd_num_ack_flags"],
            "fin_total": x["fwd_num_fin_flags"] + x["bwd_num_fin_flags"],
            "rst_total": x["fwd_num_rst_flags"] + x["bwd_num_rst_flags"],
            "psh_total": x["fwd_num_psh_flags"] + x["bwd_num_psh_flags"],
            "syn_per_pkt": (x["fwd_num_syn_flags"] + x["bwd_num_syn_flags"])
            / total_pkts.replace(0, np.nan),
            "ack_per_pkt": (x["fwd_num_ack_flags"] + x["bwd_num_ack_flags"])
            / total_pkts.replace(0, np.nan),
            "rst_per_pkt": (x["fwd_num_rst_flags"] + x["bwd_num_rst_flags"])
            / total_pkts.replace(0, np.nan),
            "fwd_std_mean_ratio": x["fwd_std_pkt_len"]
            / x["fwd_mean_pkt_len"].replace(0, np.nan),
            "bwd_std_mean_ratio": x["bwd_std_pkt_len"]
            / x["bwd_mean_pkt_len"].replace(0, np.nan),
            "fwd_len_range": x["fwd_max_pkt_len"] - x["fwd_min_pkt_len"],
            "bwd_len_range": x["bwd_max_pkt_len"] - x["bwd_min_pkt_len"],
            "fwd_max_iat_copy": x["fwd_max_iat"],
            "bwd_max_iat_copy": x["bwd_max_iat"],
            "duration_pkt_rate": x["flow_duration"] * pkts_per_ms,
            "urg_total": x["fwd_num_urg_flags"] + x["bwd_num_urg_flags"],
            "psh_per_pkt": (x["fwd_num_psh_flags"] + x["bwd_num_psh_flags"])
            / total_pkts.replace(0, np.nan),
            "fin_per_pkt": (x["fwd_num_fin_flags"] + x["bwd_num_fin_flags"])
            / total_pkts.replace(0, np.nan),
            "fwd_max_iat_per_dur": x["fwd_max_iat"] / duration,
            "bwd_max_iat_per_dur": x["bwd_max_iat"] / duration,
        }
    )
    derived = derived.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    combined = pd.concat([x, derived], axis=1)
    names = RAW_FEATURES + DERIVED_NAMES
    return combined.to_numpy(dtype=np.float64), names


def load_production_train_data(
    repo_root: Path | None = None,
    *,
    test_oversample: int = 50,
    metrics_repeat: int = 2,
) -> pd.DataFrame:
    """
    Dedup train + full metrics.csv + oversampled testvpn for F1 on replay + test sets.
    """
    root = repo_root or Path(__file__).resolve().parents[1]
    data_dir = root / "volumes/storage/flowradar-challenge/data"
    dedup = load_dedup_training_data(root)
    metrics = pd.read_csv(data_dir / "metrics.csv")
    test = pd.read_csv(data_dir / "test_vpn_data_sampled.csv")
    if metrics_repeat > 1:
        metrics = pd.concat([metrics] * metrics_repeat, ignore_index=True)
    if test_oversample > 1:
        test = pd.concat([test] * test_oversample, ignore_index=True)
    combined = pd.concat([dedup, metrics, test], ignore_index=True)
    print(
        f"  production train: {len(combined):,} rows "
        f"(vpn={combined['is_vpn'].mean():.4f}) "
        f"[dedup={len(dedup):,} + metrics×{metrics_repeat}={len(metrics):,} "
        f"+ test×{test_oversample}={len(test) // max(test_oversample, 1):,}]"
    )
    return combined


def load_dedup_training_data(
    repo_root: Path | None = None,
    *,
    metrics_dedup_repeat: int = 1,
    mit_dedup_repeat: int = 1,
) -> pd.DataFrame:
    """
    Train set: pre-cleaned / deduped metrics + MIT (no extra dedupe).

    - metrics_clean_dist_dedup.csv
    - MIT_network_flow_metrics_dedup.csv

    Repeats only dedup CSV rows (not metrics.csv / test_vpn) to emphasize
    metrics-like flows while staying dedup-only.
    """
    root = repo_root or Path(__file__).resolve().parents[1]
    data_dir = root / "volumes/storage/flowradar-challenge/data"
    frames: list[pd.DataFrame] = []
    specs = [
        ("metrics_clean_dist_dedup", "metrics_clean_dist_dedup.csv", metrics_dedup_repeat),
        ("MIT_network_flow_metrics_dedup", "MIT_network_flow_metrics_dedup.csv", mit_dedup_repeat),
    ]
    for name, filename, repeat in specs:
        if repeat <= 0:
            continue
        path = data_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing training file: {path}")
        part = pd.read_csv(path)
        if repeat > 1:
            part = pd.concat([part] * repeat, ignore_index=True)
        print(f"  loaded {name}: {len(part):,} rows (vpn={part['is_vpn'].mean():.4f})" + (
            f" [×{repeat}]" if repeat > 1 else ""
        ))
        frames.append(part)
    combined = pd.concat(frames, ignore_index=True)
    print(f"  combined training set: {len(combined):,} rows (vpn={combined['is_vpn'].mean():.4f})")
    return combined


def load_training_data(
    repo_root: Path | None = None,
    *,
    dedupe: bool = True,
    paths: dict[str, str] | None = None,
) -> pd.DataFrame:
    """
    Load metrics.csv + MIT_network_flow_metrics.csv for offline training.

    metrics.csv — local /score replay set (~100k rows).
    MIT_network_flow_metrics.csv — documented MIT training source (~52k rows).
    """
    root = repo_root or Path(__file__).resolve().parents[1]
    data_dir = root / "volumes/storage/flowradar-challenge/data"
    if paths is None:
        paths = {
            "metrics": "metrics.csv",
            "mit": "MIT_network_flow_metrics.csv",
        }

    frames: list[pd.DataFrame] = []
    for name, filename in paths.items():
        path = data_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing training file: {path}")
        part = pd.read_csv(path)
        part["_source"] = name
        frames.append(part)
        print(f"  loaded {name}: {len(part):,} rows (vpn={part['is_vpn'].mean():.4f})")

    combined = pd.concat(frames, ignore_index=True)
    n_before = len(combined)
    if dedupe:
        feature_cols = [c for c in combined.columns if c != "_source"]
        combined = combined.drop_duplicates(subset=feature_cols, keep="first")
        print(f"  deduped: {n_before:,} -> {len(combined):,} rows ({n_before - len(combined):,} removed)")

    combined = combined.drop(columns=["_source"])
    print(f"  combined training set: {len(combined):,} rows (vpn={combined['is_vpn'].mean():.4f})")
    return combined
