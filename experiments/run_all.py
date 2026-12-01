"""Run the whole study from scratch.

    python -m experiments.run_all [--skip-data] [--skip-train]

Order matters: the run-time experiments (0, 2, 4, 5) must have the machine to
themselves, so nothing here runs in parallel except dataset labelling, the
weak-formulation runs of experiment 0 and experiment 3, none of which report
wall-clock comparisons. Expect roughly three hours on an Apple M4.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time

STEPS = [
    ("data", "experiments.make_datasets"),
    ("train", "experiments.train_models"),
    ("exp0", "experiments.exp0_mip_baseline"),
    ("exp1", "experiments.exp1_accuracy"),
    ("exp2", "experiments.exp2_hybrid"),
    ("exp3", "experiments.exp3_sensitivity"),
    ("exp4", "experiments.exp4_runtime"),
    ("exp5", "experiments.exp5_backtest"),
    ("exp6", "experiments.exp6_pipeline"),
    ("exp6", "experiments.exp6_pipeline --verified"),
    ("exp6", "experiments.exp6_pipeline --sampled"),
    ("exp6", "experiments.exp6_pipeline --certified"),
    ("exp6", "experiments.exp6_pipeline --sweep"),
    ("exp7", "experiments.exp7_bounds"),
    ("exp7", "experiments.exp7_bounds --replay"),
    ("report", "stats.report"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-data", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    for tag, module in STEPS:
        if (tag == "data" and a.skip_data) or (tag == "train" and a.skip_train):
            continue
        if a.only and tag not in a.only.split(","):
            continue
        print(f"\n=== {module} ===", flush=True)
        t0 = time.perf_counter()
        subprocess.run([sys.executable, "-W", "ignore", "-m", *module.split()], check=True)
        print(f"=== {module}: {time.perf_counter() - t0:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
