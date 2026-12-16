"""Re-time a sample of instances and compare with the recorded run times.

    caffeinate -i python -m experiments.check_timing [--solver scip]

The long timed experiments ran unattended. This script re-runs CPLEX, the GNN
with the QP layer, and fix-and-solve on a sample of instances from
results/raw/runtime.csv with the machine held awake and reports the ratio of
recorded to fresh time for each. Ratios near 1 mean the recorded times are
representative. Output: results/raw/timing_check.csv
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch

from experiments.common import Predictor, add_solver_arg, load, raw_dir, use_solver
from hybrid.methods import SUBMIP, fix_and_solve
from mip.solver import solve_mip
from neural_network.decode import decode_qp


def main() -> None:
    ap = argparse.ArgumentParser()
    add_solver_arg(ap)
    use_solver(ap.parse_args())
    torch.set_num_threads(1)
    rec = pd.read_csv(raw_dir() / "runtime.csv")
    rows = []
    for dataset, model, tag in (("test", "gnn", "gnn"), ("test_n300", "gnn", "gnn"), ("real_test", "gnn_real", "gnn (real)")):
        instances, _ = load(dataset)
        by_name = {i.name: i for i in instances}
        names = [n for n in rec[rec.dataset == dataset]["instance"].unique() if n in by_name]
        names = [names[k] for k in np.linspace(0, len(names) - 1, 24).astype(int)]
        pred = Predictor(model)
        for name in names:
            inst = by_name[name]
            r = rec[(rec.dataset == dataset) & (rec.instance == name)].set_index("method")["seconds"]
            res = solve_mip(inst, SUBMIP)
            p, w, t_nn = pred(inst)
            t0 = time.perf_counter()
            decode_qp(inst, p, w)
            t_layer = time.perf_counter() - t0
            out = fix_and_solve(inst, p, 0.7)
            for method, fresh in (("cplex (0.01% gap)", res.runtime), (f"{tag} + qp layer", t_nn + t_layer),
                                  (f"{tag} + fix 70%", t_nn + out.runtime)):  # fmt: skip
                rows.append({"dataset": dataset, "instance": name, "method": method.replace(" (real)", ""),
                             "recorded": r[method], "fresh": fresh, "ratio": r[method] / fresh})  # fmt: skip
    df = pd.DataFrame(rows)
    df.to_csv(raw_dir() / "timing_check.csv", index=False)
    print(df.groupby(["dataset", "method"])["ratio"].describe()[["count", "min", "25%", "50%", "75%", "max"]].round(2))
    print("overall median ratio by method:", df.groupby("method")["ratio"].median().round(2).to_dict())


if __name__ == "__main__":
    main()
