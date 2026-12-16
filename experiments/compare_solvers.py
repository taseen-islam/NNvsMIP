"""The GNN-relax pipeline against CPLEX and against SCIP, on the same instances.

    caffeinate -i python -m experiments.compare_solvers [--only test,real_test] [--limit 40]

Six methods per instance, run one after another on one thread:

    cplex (0.01% gap)          CPLEX perspective branch-and-cut, stopped at a 0.01% gap
    scip (0.01% gap)           the same with SCIP
    pipeline [cplex]           the paper's method: GNN-relax (reads the perspective
                               relaxation) -> 16 samples -> QP layer -> 1% cascade ->
                               fix-70% repair, with every solve done by CPLEX
    pipeline [cplex+clarabel]  the same, with the relaxation (network input and cascade
                               bound) solved by Clarabel and the repair by CPLEX
    pipeline [scip]            every solve (relaxation, cascade bound, repair) by SCIP
    pipeline [scip+clarabel]   relaxation by Clarabel, repair by SCIP: a fully free setup

Every portfolio is scored against the dataset's reference label (CPLEX, 1e-6 gap)
with the project's own objective. Instances are those of experiments 4 and 6
(`exp6_pipeline.pick`), the first --limit of them per dataset.

Output: results/raw/solver_comparison_<dataset>.csv (one row per instance and
method, with a `solver` column) and a summary printed at the end. A new file:
nothing the paper uses is overwritten.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace

import numpy as np
import pandas as pd
import torch

from experiments.common import Predictor, base_row, load, write_rows
from experiments.exp6_pipeline import pick
from hybrid.methods import SUBMIP, cascade_fix
from mip.solver import backend, set_relax_solver, set_solver, solve_mip
from neural_network.decode import decode_sample
from stats.metrics import evaluate

SOLVERS = ("cplex", "scip")
PIPELINES = (("cplex", None), ("cplex", "clarabel"), ("scip", None), ("scip", "clarabel"))  # (MIP solver, relaxation solver)
BASELINE = replace(SUBMIP, mip_gap=1e-4)
THRESHOLD, COVERAGE, SAMPLES = 0.01, 0.7, 16


def run(dataset: str, limit: int) -> pd.DataFrame:
    torch.set_num_threads(1)
    pred = {(s, r): Predictor("gnn_relax", solver=s, relax_solver=r or "none") for s, r in PIPELINES}
    instances, labels = load(dataset)
    keep = pick(dataset, instances)[:limit]
    rows, t_start = [], time.perf_counter()
    for j, k in enumerate(keep):
        inst, lab = instances[k], labels[k]
        for s in SOLVERS:
            ref = solve_mip(inst, BASELINE, solver=s)
            rows.append(base_row(inst, dataset, f"{s} (0.01% gap)", solver=s, seconds=ref.runtime,
                                 status=ref.status, proven_optimal=ref.proven_optimal, **evaluate(inst, lab, ref.w)))  # fmt: skip
        for s, r in PIPELINES:
            p, w_raw, t_nn = pred[(s, r)](inst)  # includes the relaxation solve
            rel = pred[(s, r)].relaxations[inst.name]
            t0 = time.perf_counter()
            cand = decode_sample(inst, p, w_raw, n_samples=SAMPLES, seed=k).w
            t_layer = t_nn + time.perf_counter() - t0
            out = cascade_fix(inst, p, cand, threshold=THRESHOLD, coverage=COVERAGE, relaxation=rel, solver=s)
            name = f"pipeline [{s}+{r}]" if r else f"pipeline [{s}]"
            rows.append(base_row(inst, dataset, name, solver=s, relax_solver=r or s, seconds=t_layer + out.runtime,
                                 t_layer=t_layer, t_relax=rel.runtime, t_repair=out.runtime, path=out.info.get("path"),
                                 relax_bound=rel.bound, status=out.status, **evaluate(inst, lab, out.w)))  # fmt: skip
        if (j + 1) % 10 == 0 or j + 1 == len(keep):
            print(f"  {dataset}: {j + 1}/{len(keep)}  [{time.perf_counter() - t_start:.0f}s]", flush=True)
    write_rows(rows, f"solver_comparison_{dataset}")
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """One row per dataset and method; speed-ups are medians of per-instance time ratios."""
    t = df.pivot_table(index=["dataset", "instance"], columns="method", values="seconds")
    out = []
    for (dataset, method), g in df.groupby(["dataset", "method"], sort=False):
        gap = g["gap"].where(g["feasible"].astype(bool))
        tt = t.loc[dataset]
        row = {
            "dataset": dataset, "method": method, "instances": len(g),
            "feasible %": 100 * g["feasible"].astype(bool).mean(),
            "optimal % (gap <= 0.01%)": 100 * (gap <= 1e-4).mean(),
            "within 1 %": 100 * (gap <= 1e-2).mean(),
            "mean gap %": 100 * gap.mean(), "worst gap %": 100 * gap.max(),
            "median s": g["seconds"].median(), "mean s": g["seconds"].mean(),
            "median relax s": g["t_relax"].median() if "t_relax" in g else np.nan,
        }
        for base in ("cplex (0.01% gap)", "scip (0.01% gap)"):
            if method != base:
                row[f"speed-up vs {base.split()[0].upper()} (median)"] = float((tt[base] / tt[method]).median())
        if method.startswith("pipeline"):
            row["accepted %"] = 100 * (g["path"] == "accept").mean()
        out.append(row)
    cols = ["dataset", "method", "instances", "feasible %", "optimal % (gap <= 0.01%)", "within 1 %", "mean gap %",
            "worst gap %", "median s", "mean s", "median relax s", "speed-up vs CPLEX (median)",
            "speed-up vs SCIP (median)", "accepted %"]
    return pd.DataFrame(out).reindex(columns=cols)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="test,real_test")
    ap.add_argument("--limit", type=int, default=40, help="instances per dataset")
    a = ap.parse_args()
    for s in SOLVERS:
        backend(s)  # fail early if a solver is not installed
    import clarabel  # noqa: F401
    set_solver("cplex")  # outputs go to results/raw; each call names its solvers explicitly
    set_relax_solver(None)
    frames = [run(d, a.limit) for d in a.only.split(",")]
    table = summarise(pd.concat(frames, ignore_index=True))
    pd.set_option("display.width", 250)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
