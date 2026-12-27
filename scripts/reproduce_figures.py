#!/usr/bin/env python3
"""Offline reproduction of all 5 quantitative manuscript figures (Figs. 1 and 3-6) from audited JSONs.

Writes outputs to `--output-dir` (default: `build/figures/`) so running this script NEVER modifies
or pollutes tracked repository paths.

Note: Figs. 2 and 7 display raw FastSearch satellite/thermal image tiles, which are not
redistributed in this repository pending dataset redistribution clearance.
"""

import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
FIG_SCRIPTS = [
    ("Fig. 1", "figures/build_cross_sortie_protocol.py", "cross_sortie_protocol.pdf"),
    ("Fig. 3", "figures/build_cross_tier_trajectories.py", "cross_tier_trajectories.pdf"),
    ("Fig. 4", "figures/build_same_sortie_figure.py", "same_sortie_disentanglement.pdf"),
    ("Fig. 5", "figures/build_multiseed_and_inversion.py", "multiseed_and_paradigm_inversion.pdf"),
    ("Fig. 6", "figures/build_factorial_and_fusion.py", "factorial_and_pareto_fusion.pdf"),
]


def main() -> int:
    ap = argparse.ArgumentParser(description="Regenerate all 5 quantitative figures into an output directory.")
    ap.add_argument("--output-dir", type=Path, default=REPO / "build/figures",
                    help="Destination directory for generated PDFs (default: build/figures).")
    args = ap.parse_args()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    for label, script_rel, pdf_name in FIG_SCRIPTS:
        script = REPO / script_rel
        print(f"Running {label}: {script_rel} -> {out_dir / pdf_name} ...")
        res = subprocess.run(
            [sys.executable, str(script), "--output-dir", str(out_dir)],
            cwd=str(REPO),
            check=False,
        )
        if res.returncode != 0:
            print(f"FAILED {label} (exit {res.returncode})")
            return res.returncode
        out_path = out_dir / pdf_name
        if not out_path.exists() or out_path.stat().st_size < 1000:
            print(f"MISSING OR EMPTY OUTPUT: {out_path}")
            return 1
        print(f"  OK -> {out_path} ({out_path.stat().st_size:,} bytes)")
    print(f"ALL 5 QUANTITATIVE FIGURES GENERATED CLEANLY IN {out_dir}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
