"""How tight can the pipeline's lower bound be made, and at what cost?

    caffeinate -i python -m experiments.exp7_bounds [--only test,real_test]

For every instance of the run-time experiment, four valid lower bounds on the
optimal tracking variance are computed and timed:

    relax       continuous relaxation of the perspective model (the current bound)
    root        CPLEX's root node: the relaxation strengthened by CPLEX's cutting
                planes, with branching switched off (node limit 0)
    bb_0.1s     the best bound after 0.1 seconds of branch-and-cut
    bb_0.3s     the best bound after 0.3 seconds of branch-and-cut
    fixcert     a bound built from the fix-and-solve repair itself. CPLEX proves
                the repaired portfolio optimal inside the region where the
                network's fixings hold (bound L_in). Any better portfolio must
                overturn at least one fixing, so a second relaxation with
                sum_{fixed to 0} z + sum_{fixed to 1} (1 - z) >= 1 bounds the
                rest (L_out). min(L_in, L_out) is a valid global bound, and it
                is combined with the plain relaxation by taking the larger.

and compared with the optimum (the reference label). The second part replays
the verified pipeline (16-sample candidate, fix-70% repair) with each bound in
place of the relaxation bound, using the portfolios and times recorded in
results/raw/pipeline_sampled_*.csv, and estimates how many full-CPLEX
fallbacks each bound would avoid.

Outputs: results/raw/bounds_<dataset>.csv, results/raw/bounds_replay.csv
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from experiments.common import RAW, load, write_rows
from experiments.exp6_pipeline import pick
from hybrid.methods import SUBMIP, confident_fixings, flipped_region_bound
from mip.cplex_solver import MIPConfig, PortfolioModel, solve_mip  # noqa: F401

DATASETS = ("test", "test_n200", "test_n300", "real_test")


def cplex_bound(inst, time_limit: float, node_limit: int | None) -> tuple:
    """(best bound, seconds) of a branch-and-cut run stopped by a node or time limit."""
    t0 = time.perf_counter()
    model = PortfolioModel(inst, "perspective")
    if node_limit is not None:
        model.cpx.parameters.mip.limits.nodes.set(node_limit)
    res = model.solve(MIPConfig(time_limit=time_limit))
    return res.bound, time.perf_counter() - t0


def timed_flipped_bound(inst, zeros, ones) -> tuple:
    """(flipped-region bound, seconds); see `hybrid.methods.flipped_region_bound`."""
    t0 = time.perf_counter()
    return flipped_region_bound(inst, zeros, ones), time.perf_counter() - t0


def measure(dataset: str) -> None:
    import torch

    from experiments.common import Predictor

    torch.set_num_threads(1)
    pred = Predictor("gnn_real" if dataset == "real_test" else "gnn")
    instances, labels = load(dataset)
    rows = []
    for k in pick(dataset, instances):
        inst, lab = instances[k], labels[k]
        t0 = time.perf_counter()
        from mip.cplex_solver import solve_relaxation

        rel = solve_relaxation(inst)
        row = {"dataset": dataset, "instance": inst.name, "n": inst.n, "level": inst.level, "optimum": lab.objective,
               "relax": rel.bound, "t_relax": time.perf_counter() - t0}  # fmt: skip
        row["root"], row["t_root"] = cplex_bound(inst, 60.0, 0)
        for tl in (0.1, 0.3):
            row[f"bb_{tl}s"], row[f"t_bb_{tl}s"] = cplex_bound(inst, tl, None)
        p, _, _ = pred(inst)
        zeros, ones = confident_fixings(p, inst.K, 0.7)
        t1 = time.perf_counter()
        sub = solve_mip(inst, SUBMIP, fix_zero=zeros, fix_one=ones)
        row["t_sub"] = time.perf_counter() - t1
        row["sub_bound"] = sub.bound if sub.feasible else (np.inf if sub.infeasible else -np.inf)
        row["out_bound"], row["t_out"] = timed_flipped_bound(inst, zeros, ones)
        row["fixcert"] = max(rel.bound, min(row["sub_bound"], row["out_bound"]))
        row["t_fixcert"] = row["t_out"]  # extra cost on top of the relaxation and the repair, which the pipeline already pays
        rows.append(row)
    write_rows(rows, f"bounds_{dataset}")


def replay() -> None:
    """Re-run the verified decision with each bound, using recorded portfolios and times."""
    b = pd.concat([pd.read_csv(RAW / f"bounds_{d}.csv") for d in DATASETS], ignore_index=True)
    s = pd.concat([pd.read_csv(RAW / f"pipeline_sampled_{d}.csv") for d in DATASETS], ignore_index=True)
    c = pd.concat([pd.read_csv(RAW / f"pipeline_{d}.csv") for d in DATASETS], ignore_index=True)
    cplex = c[c.method == "cplex (0.01% gap)"].set_index(["dataset", "instance"])["seconds"]
    rows = []
    for th in (0.01, 0.02, 0.05):
        # The unverified pipeline at this threshold gives the portfolio that the check is applied to.
        name = f"16 samples, cascade {int(100 * th)}%, fix 70% repair"
        if not (s.method == name).any():
            name = "16 samples, cascade 5%, fix 70% repair" if th == 0.05 else "16 samples, cascade 1%, fix 70% repair"
        u = s[s.method == name].merge(b, on=["dataset", "instance"]).set_index(["dataset", "instance"])
        u["obj"] = u["objective"]
        for bound in ("relax", "root", "bb_0.1s", "bb_0.3s", "fixcert"):
            if bound == "fixcert":
                # Accepted portfolios are judged by the relaxation as before; repaired ones get the extra solve.
                L = np.where(u["path"] == "fix", u["fixcert"], u["relax"])
                t_bound = u["t_relax"] + np.where(u["path"] == "fix", u["t_fixcert"], 0.0)
            else:
                # Time of the bound replaces the time of the relaxation solve already inside the recorded time.
                L = u[bound]
                t_bound = u[f"t_{bound}"]
            certified = (u["obj"] - L) / u["obj"] <= th + 1e-12
            fallback = ~certified
            t = u["seconds"] - u["t_relax"] + t_bound + np.where(fallback, cplex.loc[u.index], 0.0)
            gap = np.where(fallback, 0.0, u["gap"])  # a fallback returns the optimum
            ratio = t / cplex.loc[u.index]
            for grp, idx in (("in-distribution", u.index.get_level_values(0) == "test"),
                             ("200-300 assets", u.index.get_level_values(0).isin(["test_n200", "test_n300"])),
                             ("Nasdaq-100", u.index.get_level_values(0) == "real_test")):  # fmt: skip
                rows.append({"threshold": th, "bound": bound, "set": grp, "certified": float(certified[idx].mean()),
                             "fallback": float(fallback[idx].mean()), "max_gap": float(np.max(gap[idx])),
                             "median_speedup": float((1 / ratio[idx]).median()),
                             "mean_speedup": float(cplex.loc[u.index][idx].mean() / t[idx].mean()),
                             "slower_than_cplex": float((ratio[idx] > 1).mean()), "worst_ratio": float(ratio[idx].max())})  # fmt: skip
    write_rows(rows, "bounds_replay")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(DATASETS))
    ap.add_argument("--replay", action="store_true", help="only replay the pipeline with the measured bounds")
    a = ap.parse_args()
    if a.replay:
        replay()
        return
    for d in a.only.split(","):
        measure(d)


if __name__ == "__main__":
    main()
