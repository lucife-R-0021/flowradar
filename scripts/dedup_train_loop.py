#!/usr/bin/env python3
"""
Dedup-only train loop: metrics_clean_dist_dedup + MIT_network_flow_metrics_dedup only.
Retrain until holdout F1 > target on metrics, MIT, and testvpn (or exhaust configs).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PY = REPO_ROOT / ".venv/Scripts/python.exe"
if not PY.exists():
    PY = Path(sys.executable)

META_PATH = REPO_ROOT / "scripts/.train_artifacts/meta_layer.json"


def run(cmd: list[str]) -> int:
    print(f"\n>>> {' '.join(cmd)}\n", flush=True)
    return subprocess.call(cmd, cwd=REPO_ROOT)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=float, default=0.91)
    parser.add_argument(
        "--metrics-repeats",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4, 5],
        help="Repeat metrics_clean_dist_dedup only (dedup file, not metrics.csv)",
    )
    args = parser.parse_args()
    py = str(PY)

    for repeat in args.metrics_repeats:
        print(f"\n{'=' * 60}\nDedup loop: metrics_dedup_repeat={repeat}\n{'=' * 60}")
        rc = run(
            [
                py,
                "scripts/train_dedup_fast.py",
                "--metrics-dedup-repeat",
                str(repeat),
            ]
        )
        if rc != 0:
            print(f"train_dedup_fast failed (exit {rc})")
            continue

        run([py, "scripts/generate_submission.py"])
        run([py, "scripts/tune_dedup_val.py"])
        run([py, "scripts/generate_submission.py"])
        rc = run([py, "scripts/holdout_scores.py", "--target", str(args.target)])
        if rc == 0:
            print(f"\nSUCCESS: all holdout sets >= {args.target} with metrics_dedup_repeat={repeat}")
            return 0

    print(f"\nStopped: no config reached holdout F1 >= {args.target} on all three sets.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
