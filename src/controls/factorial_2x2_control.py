#!/usr/bin/env python3
"""Seed-43 2x2 auxiliary-supervision factorial ablation driver (CSC-Only and DSA-Only).

Inherits the exact verified CLI flags from `src/core/strong_dac_repeat.py` and invokes
`src/core/train_branch_balanced_dsa.py` (which configures the Ascend runtime, backward loss
scaling of 65,536, and `src/core/fda_frozen_train_20261020.py`), toggling auxiliary loss weights:
  - info_only (Sample4Geo): --dsa-gate 0 --cls-lambda 0.0
  - csc_only:               --dsa-gate 0 --cls-lambda 0.1
  - dsa_only:               --dsa-gate 1 --cls-lambda 0.0
  - dac_both (Strong DAC):  --dsa-gate 1 --cls-lambda 0.1

Note: Full retraining additionally requires the upstream ConvNeXt-Base DAC implementation
(Apache-2.0) and an Ascend 910ProB NPU runtime (PyTorch 2.6 + torch-npu).
"""

import argparse
import subprocess
import sys
from pathlib import Path

CONFIGS = {
    "info_only": ["--dsa-gate", "0", "--cls-lambda", "0.0"],
    "csc_only":  ["--dsa-gate", "0", "--cls-lambda", "0.1"],
    "dsa_only":  ["--dsa-gate", "1", "--cls-lambda", "0.0"],
    "dac_both":  ["--dsa-gate", "1", "--cls-lambda", "0.1"],
}


def build_command(
    arm: str,
    train_entry: Path,
    data_dir: Path,
    out_dir: Path,
    seed: int = 43,
    python_exe: str = sys.executable,
) -> list[str]:
    """Construct the exact matched CLI command verified against fda_frozen_train_20261020.py."""
    if arm not in CONFIGS:
        raise ValueError(f"Unknown arm {arm!r}; choose from {sorted(CONFIGS)}")
    cmd = [
        python_exe,
        str(train_entry),
        "--branch-dsa", "off",
        "--backward-scale", "65536",
        "--data", str(data_dir),
        "--out", str(out_dir),
        "--seed", str(seed),
        "--img-size", "384",
        "--batch-size", "8",
        "--epochs", "40",
        "--eval-every", "5",
        "--num-workers", "4",
        "--backbone", "convnext",
        "--dsa", "mse",
        "--label", "ir",
        "--eval-xacc", "0",
        "--grad-every", "0",
        "--diag-eval-guard", "1",
    ]
    cmd.extend(CONFIGS[arm])
    return cmd


def main() -> int:
    ap = argparse.ArgumentParser(description="Build or launch a matched 2x2 auxiliary-supervision factorial run.")
    ap.add_argument("--arm", required=True, choices=sorted(CONFIGS))
    ap.add_argument("--train-entry", type=Path, default=Path("src/core/train_branch_balanced_dsa.py"))
    ap.add_argument("--data", type=Path, required=True, help="Path to FastSearch gs-fly2-ir directory.")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for run artifacts.")
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cmd = build_command(args.arm, args.train_entry, args.data, args.out, seed=args.seed)
    print("Command:", " ".join(cmd))
    if args.dry_run:
        return 0
    return subprocess.run(cmd, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
