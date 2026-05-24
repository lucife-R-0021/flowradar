#!/usr/bin/env python3
"""Generate submissions.py from scripts/.train_artifacts/distilled_weights.json."""

from __future__ import annotations

import inspect
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import feature_engineering as fe
from feature_engineering import RAW_FEATURES, extract_feature_vector

REPO_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_PATH = REPO_ROOT / "scripts/.train_artifacts/distilled_weights.json"
RULES_PATH = REPO_ROOT / "scripts/.train_artifacts/ensemble_rules.json"
META_PATH = REPO_ROOT / "scripts/.train_artifacts/meta_layer.json"
PROD_RULES_PATH = REPO_ROOT / "scripts/.train_artifacts/production_rules.json"
SUBMISSION_PATH = (
    REPO_ROOT / "src/flr_challenge/challenge/flowradar/src/submissions.py"
)
MINER_COMMIT_PATH = REPO_ROOT / "examples/miner_commit/src/commit/submissions.py"
MAX_LINES = 1000


def _extract_function_source() -> str:
    src = inspect.getsource(extract_feature_vector)
    src = re.sub(r"^def extract_feature_vector", "def _extract_vector", src, count=1)
    helper_src = inspect.getsource(fe._f)
    ratio_src = inspect.getsource(fe._ratio)
    return helper_src + "\n\n" + ratio_src + "\n\n" + src


def _meta_block(meta: dict) -> str:
    boost = meta.get("mlp_boost_threshold")
    boost_line = (
        f"MLP_BOOST_THRESHOLD = {boost!r}\n\n"
        if boost is not None
        else "MLP_BOOST_THRESHOLD = None\n\n"
    )
    lines = [
        "\n# Production-calibrated meta-layer on MLP score + flow signals.\n",
        boost_line,
        f"META_THRESHOLD = {meta['threshold']!r}\n",
        "META_INTERCEPT = " + repr(meta["intercept"]) + "\n",
        "META_COEF = (\n",
    ]
    for c in meta["coef"]:
        lines.append(f"    {c!r},\n")
    lines.append(")\nMETA_SCALER_MEAN = (\n")
    for v in meta["scaler_mean"]:
        lines.append(f"    {v!r},\n")
    lines.append(")\nMETA_SCALER_SCALE = (\n")
    for v in meta["scaler_scale"]:
        lines.append(f"    {v!r},\n")
    lines.append(")\n\n")
    lines.append(
        '''
def _meta_vector(features: dict[str, Any], mlp_score: float) -> list[float]:
    duration = _f(features, "flow_duration")
    fwd_pkts = _f(features, "fwd_num_pkts")
    bwd_pkts = _f(features, "bwd_num_pkts")
    total = fwd_pkts + bwd_pkts
    fwd_sum = _f(features, "fwd_sum_pkt_len")
    bwd_sum = _f(features, "bwd_sum_pkt_len")
    pkts_ms = total / duration if duration > 0 else 0.0
    bwd_fwd = bwd_sum / fwd_sum if fwd_sum > 0 else 0.0
    fwd_iat = _f(features, "fwd_mean_iat")
    bwd_iat = _f(features, "bwd_mean_iat")
    log_dur = math.log1p(max(duration, 0.0))
    fin_total = _f(features, "fwd_num_fin_flags") + _f(features, "bwd_num_fin_flags")
    psh_total = _f(features, "fwd_num_psh_flags") + _f(features, "bwd_num_psh_flags")
    bytes_ms = (fwd_sum + bwd_sum) / duration if duration > 0 else 0.0
    return [
        mlp_score,
        mlp_score * mlp_score,
        duration,
        log_dur,
        pkts_ms,
        bwd_fwd,
        fwd_iat,
        bwd_iat,
        _f(features, "fwd_mean_pkt_len"),
        _f(features, "bwd_mean_pkt_len"),
        _f(features, "fwd_std_pkt_len"),
        _f(features, "bwd_std_pkt_len"),
        fwd_pkts,
        abs(fwd_iat - bwd_iat),
        bytes_ms,
        fin_total / total if total > 0 else 0.0,
        psh_total / total if total > 0 else 0.0,
        mlp_score * log_dur,
        mlp_score * pkts_ms,
    ]


def _meta_logit(vec: list[float]) -> float:
    scaled = [
        (v - META_SCALER_MEAN[i]) / META_SCALER_SCALE[i]
        if META_SCALER_SCALE[i] > 1e-12
        else 0.0
        for i, v in enumerate(vec)
    ]
    s = META_INTERCEPT
    for i, v in enumerate(scaled):
        s += META_COEF[i] * v
    return s


def _meta_prob(features: dict[str, Any], mlp_score: float) -> float:
    vec = _meta_vector(features, mlp_score)
    logit = _meta_logit(vec)
    if logit >= 0.0:
        return 1.0 / (1.0 + math.exp(-logit))
    e = math.exp(logit)
    return e / (1.0 + e)


def _meta_predict(features: dict[str, Any], mlp_score: float) -> bool:
    if MLP_BOOST_THRESHOLD is not None and mlp_score >= MLP_BOOST_THRESHOLD:
        return True
    return _meta_prob(features, mlp_score) >= META_THRESHOLD

'''
    )
    return "".join(lines)


def _production_rules_block(rules: list[dict]) -> str:
    lines = ["\nPRODUCTION_RULES = (\n"]
    for r in rules:
        lines.append(f"    {r!r},\n")
    lines.append(")\n\n")
    lines.append(
        '''
def _rule_feature_value(features: dict[str, Any], name: str) -> float:
    if name == "pkts_per_ms":
        d = _f(features, "flow_duration")
        t = _f(features, "fwd_num_pkts") + _f(features, "bwd_num_pkts")
        return t / d if d > 0 else 0.0
    if name == "bwd_fwd_len_ratio":
        fs = _f(features, "fwd_sum_pkt_len")
        bs = _f(features, "bwd_sum_pkt_len")
        return bs / fs if fs > 0 else 0.0
    return _f(features, name)


def _apply_production_rules(
    features: dict[str, Any], mlp_score: float, meta_vpn: bool
) -> bool:
    pred = meta_vpn
    for rule in PRODUCTION_RULES:
        if rule["feature"] == "mlp_score":
            v = mlp_score
        elif rule["feature"] == "meta_prob":
            v = _meta_prob(features, mlp_score)
        else:
            v = _rule_feature_value(features, rule["feature"])
        t = rule["threshold"]
        hit = v > t if rule["op"] == "gt" else v < t
        if not hit:
            continue
        if rule["type"] == "force_vpn":
            pred = True
        elif rule["type"] == "force_not_vpn":
            pred = False
    return pred

'''
    )
    return "".join(lines)


def _ensemble_block(rules: list[dict]) -> str:
    lines = [
        "\n# Phase-2c: MLP + enterprise flow heuristics (greedy F1 tuning).\n",
        "ENSEMBLE_RULES = (\n",
    ]
    for r in rules:
        lines.append(f"    {r!r},\n")
    lines.append(")\n\n")
    lines.append(
        '''
def _rule_feature_value(features: dict[str, Any], name: str) -> float:
    if name == "pkts_per_ms":
        d = _f(features, "flow_duration")
        t = _f(features, "fwd_num_pkts") + _f(features, "bwd_num_pkts")
        return t / d if d > 0 else 0.0
    if name == "bwd_fwd_len_ratio":
        fs = _f(features, "fwd_sum_pkt_len")
        bs = _f(features, "bwd_sum_pkt_len")
        return bs / fs if fs > 0 else 0.0
    return _f(features, name)


def _apply_ensemble(features: dict[str, Any], mlp_vpn: bool) -> bool:
    pred = mlp_vpn
    for rule in ENSEMBLE_RULES:
        v = _rule_feature_value(features, rule["feature"])
        t = rule["threshold"]
        hit = v > t if rule["op"] == "gt" else v < t
        if not hit:
            continue
        if rule["type"] == "force_vpn":
            pred = True
        elif rule["type"] == "force_not_vpn":
            pred = False
    return pred

'''
    )
    return "".join(lines)


def _inference_tail(has_ensemble: bool, has_meta: bool, has_prod_rules: bool) -> str:
    if has_meta and has_prod_rules:
        detect_body = (
            "        mlp_vpn = _meta_predict(features, score)\n"
            "        return _apply_production_rules(features, score, mlp_vpn)\n"
        )
    elif has_meta:
        detect_body = "        return _meta_predict(features, score)\n"
    elif has_ensemble:
        detect_body = (
            "        mlp_vpn = score >= DECISION_THRESHOLD\n"
            "        return _apply_ensemble(features, mlp_vpn)\n"
        )
    else:
        detect_body = "        return score >= DECISION_THRESHOLD\n"
    return f'''

def _scale(vec: list[float]) -> list[float]:
    out: list[float] = []
    for i, v in enumerate(vec):
        mean = SCALER_MEAN[i]
        scale = SCALER_SCALE[i]
        out.append((v - mean) / scale if scale > 1e-12 else 0.0)
    return out


def _relu(x: float) -> float:
    return x if x > 0.0 else 0.0


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _mlp_forward(vec: list[float]) -> float:
    activation = vec
    for layer in LAYERS:
        weights = layer["weights"]
        bias = layer["bias"]
        act = layer["activation"]
        nxt: list[float] = []
        for j in range(len(bias)):
            s = bias[j]
            row = weights[j]
            for i, val in enumerate(activation):
                s += row[i] * val
            if act == "relu":
                s = _relu(s)
            nxt.append(s)
        activation = nxt
    return activation[0]


def detect_vpn(features: dict[str, Any]) -> bool:
    try:
        vec = _extract_vector(features)
        scaled = _scale(vec)
        score = _sigmoid(_mlp_forward(scaled))
{detect_body}    except Exception as exc:
        logger.error("detect_vpn failed: %s", exc)
        return False


__all__ = ["detect_vpn"]
'''


def main() -> None:
    data = json.loads(WEIGHTS_PATH.read_text(encoding="utf-8"))
    parts = [
        "import logging\nimport math\nfrom typing import Any\n\n",
        "logger = logging.getLogger(__name__)\n\n",
        "# Phase-2d: OOF-stacked MLP + meta-layer (SN61 FlowRadar).\n\n",
        "RAW_FEATURES = (\n",
    ]
    parts.append(",\n".join(f'    "{n}"' for n in RAW_FEATURES))
    parts.append("\n)\n\n")
    parts.append(f"DECISION_THRESHOLD = {data['decision_threshold']!r}\n\n")
    parts.append("SCALER_MEAN = (\n")
    for v in data["scaler_mean"]:
        parts.append(f"    {v!r},\n")
    parts.append(")\n\nSCALER_SCALE = (\n")
    for v in data["scaler_scale"]:
        parts.append(f"    {v!r},\n")
    parts.append(")\n\nLAYERS = (\n")
    for layer in data["layers"]:
        parts.append("    {\n")
        parts.append(f'        "activation": {layer["activation"]!r},\n')
        parts.append(f'        "bias": {tuple(layer["bias"])!r},\n')
        parts.append('        "weights": (\n')
        for row in layer["weights"]:
            parts.append(f"            {tuple(row)!r},\n")
        parts.append("        ),\n")
        parts.append("    },\n")
    parts.append(")\n\n")
    rules: list[dict] = []
    prod_rules: list[dict] = []
    meta: dict | None = None
    if META_PATH.exists():
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        parts.append(_meta_block(meta))
        print(
            f"Meta-layer: threshold={meta.get('threshold')} "
            f"est. F1={meta.get('production_f1_estimate', meta.get('full_f1', '?'))}"
        )
    if PROD_RULES_PATH.exists():
        prod_rules = json.loads(PROD_RULES_PATH.read_text(encoding="utf-8")).get("rules", [])
        if prod_rules:
            parts.append(_production_rules_block(prod_rules))
            print(f"Production rules: {len(prod_rules)}")
    elif RULES_PATH.exists():
        rules = json.loads(RULES_PATH.read_text(encoding="utf-8")).get("rules", [])
        if rules:
            parts.append(_ensemble_block(rules))
    parts.append(_extract_function_source())
    parts.append(
        _inference_tail(
            has_ensemble=bool(rules),
            has_meta=meta is not None,
            has_prod_rules=bool(prod_rules),
        )
    )

    content = "".join(parts)
    line_count = len(content.splitlines())
    if line_count > MAX_LINES:
        raise SystemExit(
            f"Generated submission has {line_count} lines (limit {MAX_LINES}). "
            "Use a smaller MLP architecture."
        )

    SUBMISSION_PATH.write_text(content, encoding="utf-8")
    MINER_COMMIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    MINER_COMMIT_PATH.write_text(content, encoding="utf-8")
    print(f"Architecture: {data.get('architecture', 'unknown')}")
    print(f"Features: {data.get('n_features', len(data['scaler_mean']))}")
    print(f"Wrote {SUBMISSION_PATH} ({line_count} lines)")
    print(f"Wrote {MINER_COMMIT_PATH}")


if __name__ == "__main__":
    main()
