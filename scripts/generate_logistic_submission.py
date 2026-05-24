#!/usr/bin/env python3
"""Generate pure-logistic submissions.py (high-recall production style)."""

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
LOGISTIC_PATH = REPO_ROOT / "scripts/.train_artifacts/logistic_weights.json"
SUBMISSION_PATH = (
    REPO_ROOT / "src/flr_challenge/challenge/flowradar/src/submissions.py"
)
MINER_COMMIT_PATH = REPO_ROOT / "examples/miner_commit/src/commit/submissions.py"
MAX_LINES = 1000


def _extract_source() -> str:
    src = inspect.getsource(extract_feature_vector)
    src = re.sub(r"^def extract_feature_vector", "def _extract_vector", src, count=1)
    return (
        inspect.getsource(fe._f)
        + "\n\n"
        + inspect.getsource(fe._ratio)
        + "\n\n"
        + src
        + """

def _scale(vec: list[float], mean: tuple[float, ...], scale: tuple[float, ...]) -> list[float]:
    out: list[float] = []
    for i, v in enumerate(vec):
        s = scale[i]
        out.append((v - mean[i]) / s if s > 1e-12 else 0.0)
    return out


def _logistic_prob(vec: list[float]) -> float:
    scaled = _scale(vec, SCALER_MEAN, SCALER_SCALE)
    logit = LOGISTIC_INTERCEPT
    for i, v in enumerate(scaled):
        logit += LOGISTIC_COEF[i] * v
    if logit >= 0.0:
        return 1.0 / (1.0 + math.exp(-logit))
    e = math.exp(logit)
    return e / (1.0 + e)


def detect_vpn(features: dict[str, Any]) -> bool:
    try:
        vec = _extract_vector(features)
        return _logistic_prob(vec) >= DECISION_THRESHOLD
    except Exception as exc:
        logger.error("detect_vpn failed: %s", exc)
        return False


__all__ = ["detect_vpn"]
"""
    )


def main() -> None:
    data = json.loads(LOGISTIC_PATH.read_text(encoding="utf-8"))
    parts = [
        "import logging\nimport math\nfrom typing import Any\n\n",
        "logger = logging.getLogger(__name__)\n\n",
        "# Production-tuned logistic regression (SN61 FlowRadar).\n\n",
        "RAW_FEATURES = (\n",
        ",\n".join(f'    "{n}"' for n in RAW_FEATURES),
        "\n)\n\n",
        f"DECISION_THRESHOLD = {data['threshold']!r}\n",
        f"LOGISTIC_INTERCEPT = {data['intercept']!r}\n\n",
        "LOGISTIC_COEF = (\n",
    ]
    for c in data["coef"]:
        parts.append(f"    {c!r},\n")
    parts.append(")\n\nSCALER_MEAN = (\n")
    for v in data["scaler_mean"]:
        parts.append(f"    {v!r},\n")
    parts.append(")\n\nSCALER_SCALE = (\n")
    for v in data["scaler_scale"]:
        parts.append(f"    {v!r},\n")
    parts.append(")\n\n")
    parts.append(_extract_source())

    content = "".join(parts)
    n = len(content.splitlines())
    if n > MAX_LINES:
        raise SystemExit(f"{n} lines exceeds {MAX_LINES}")

    SUBMISSION_PATH.write_text(content, encoding="utf-8")
    MINER_COMMIT_PATH.write_text(content, encoding="utf-8")
    print(f"Wrote logistic submission ({n} lines) full_f1={data.get('full_f1', '?')}")


if __name__ == "__main__":
    main()
