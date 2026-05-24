#!/usr/bin/env python3
"""Phase 2c meta-layer: logistic stack on MLP score + flow signals."""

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
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src/flr_challenge/challenge/flowradar/src"))

from submissions import DECISION_THRESHOLD, _extract_vector, _mlp_forward, _scale  # noqa: E402

DATA_PATH = REPO_ROOT / "volumes/storage/flowradar-challenge/data/metrics.csv"
META_PATH = REPO_ROOT / "scripts/.train_artifacts/meta_layer.json"


def meta_row(df: pd.DataFrame, scores: np.ndarray) -> np.ndarray:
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
    return np.column_stack(
        [
            scores,
            duration,
            np.log1p(duration),
            pkts_ms,
            bwd_fwd,
            df["fwd_mean_iat"].to_numpy(dtype=np.float64),
            df["bwd_mean_iat"].to_numpy(dtype=np.float64),
            df["fwd_mean_pkt_len"].to_numpy(dtype=np.float64),
            df["bwd_mean_pkt_len"].to_numpy(dtype=np.float64),
            df["fwd_std_pkt_len"].to_numpy(dtype=np.float64),
            df["bwd_std_pkt_len"].to_numpy(dtype=np.float64),
            df["fwd_num_pkts"].to_numpy(dtype=np.float64),
            (df["fwd_mean_iat"] - df["bwd_mean_iat"]).abs().to_numpy(dtype=np.float64),
        ]
    )


META_NAMES = [
    "mlp_score",
    "flow_duration",
    "log_flow_duration",
    "pkts_per_ms",
    "bwd_fwd_len_ratio",
    "fwd_mean_iat",
    "bwd_mean_iat",
    "fwd_mean_pkt_len",
    "bwd_mean_pkt_len",
    "fwd_std_pkt_len",
    "bwd_std_pkt_len",
    "fwd_num_pkts",
    "iat_asymmetry",
]


def build_meta_vector(features: dict, mlp_score: float) -> list[float]:
    duration = float(features.get("flow_duration", 0))
    fwd_pkts = float(features.get("fwd_num_pkts", 0))
    bwd_pkts = float(features.get("bwd_num_pkts", 0))
    total = fwd_pkts + bwd_pkts
    fwd_sum = float(features.get("fwd_sum_pkt_len", 0))
    bwd_sum = float(features.get("bwd_sum_pkt_len", 0))
    pkts_ms = total / duration if duration > 0 else 0.0
    bwd_fwd = bwd_sum / fwd_sum if fwd_sum > 0 else 0.0
    fwd_iat = float(features.get("fwd_mean_iat", 0))
    bwd_iat = float(features.get("bwd_mean_iat", 0))
    return [
        mlp_score,
        duration,
        __import__("math").log1p(max(duration, 0.0)),
        pkts_ms,
        bwd_fwd,
        fwd_iat,
        bwd_iat,
        float(features.get("fwd_mean_pkt_len", 0)),
        float(features.get("bwd_mean_pkt_len", 0)),
        float(features.get("fwd_std_pkt_len", 0)),
        float(features.get("bwd_std_pkt_len", 0)),
        fwd_pkts,
        abs(fwd_iat - bwd_iat),
    ]


def tune_threshold(proba: np.ndarray, y: np.ndarray) -> float:
    best_t, best_f1 = 0.5, 0.0
    for t in np.linspace(0.05, 0.95, 181):
        f1 = f1_score(y, proba >= t)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    y = df["is_vpn"].astype(int).to_numpy()
    print("Scoring with MLP...")
    scores = np.array(
        [_mlp_forward(_scale(_extract_vector(r.drop("is_vpn").to_dict()))) for _, r in df.iterrows()]
    )
    x_meta = meta_row(df, scores)
    x_train, x_hold, y_train, y_hold, s_train, s_hold = train_test_split(
        x_meta, y, scores, test_size=0.2, random_state=42, stratify=y
    )

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=3000, class_weight="balanced", C=0.5)),
        ]
    )
    pipe.fit(x_train, y_train)
    hold_proba = pipe.predict_proba(x_hold)[:, 1]
    hold_t = tune_threshold(hold_proba, y_hold)
    hold_pred = hold_proba >= hold_t
    print(
        f"Holdout F1={f1_score(y_hold, hold_pred):.4f} "
        f"P={precision_score(y_hold, hold_pred):.4f} R={recall_score(y_hold, hold_pred):.4f}"
    )

    pipe.fit(x_meta, y)
    full_proba = pipe.predict_proba(x_meta)[:, 1]
    full_t = tune_threshold(full_proba, y)
    full_pred = full_proba >= full_t
    print(
        f"Full F1={f1_score(y, full_pred):.4f} "
        f"P={precision_score(y, full_pred):.4f} R={recall_score(y, full_pred):.4f}"
    )

    mlp_only = f1_score(y, scores >= DECISION_THRESHOLD)
    print(f"MLP-only F1={mlp_only:.4f}")

    scaler = pipe.named_steps["scaler"]
    clf = pipe.named_steps["clf"]
    payload = {
        "meta_names": META_NAMES,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "coef": clf.coef_[0].tolist(),
        "intercept": float(clf.intercept_[0]),
        "threshold": full_t,
        "holdout_f1": float(f1_score(y_hold, hold_pred)),
        "full_f1": float(f1_score(y, full_pred)),
        "mlp_only_f1": float(mlp_only),
    }
    META_PATH.parent.mkdir(parents=True, exist_ok=True)
    META_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {META_PATH}")


if __name__ == "__main__":
    main()
