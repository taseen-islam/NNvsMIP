"""Section 3.1 - the conventional optimization baseline.

    python -m experiments.exp0_mip_baseline [--per-cell 10] [--weak-limit 10]

Compares, on the same instances,
    three formulations   big-M, split, perspective
    two tree searches    plain branch-and-bound, CPLEX branch-and-cut
and for the perspective model also
    CPLEX's default MIQCP settings (outer approximation, default cone tolerance),
    looser stopping gaps (1% and 5%), and the MIP emphasis settings.

Each run records status, objective, bound, gap, nodes, run time, constraint
violations, whether optimality was proven within the time limit, and the
incumbent trajectory.

Timing. Everything is single threaded. The perspective runs are sequential on
an otherwise idle machine. The big-M and split runs almost always stop at the
time limit, so they are run four at a time; for them the reported quantity is
the gap reached, not the time.

Outputs (results/raw): mip_baseline_weak.csv, mip_baseline_strong.csv,
         mip_trajectories_{weak,strong}.json, mip_root_gaps.csv, mip_emphasis.csv
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from dataclasses import replace

import numpy as np

from experiments.common import add_solver_arg, load, raw_dir, use_solver, write_rows
from mip.solver import MIPConfig, get_solver, solve_mip, solve_relaxation
from mip.formulation import check
from stats.metrics import FEAS_TOL, primal_integral


def pick_instances(per_cell: int) -> list:
    """(cell, instance, label): sizes 50-300 at level "factor", and levels
    "basic" / "full" at 100 names."""
    out = []
    test = list(zip(*load("test")))
    for n in (50, 100):
        cell = [(i, lab) for i, lab in test if i.n == n and i.level == "factor"][:per_cell]
        out += [(f"n{n}-factor", i, lab) for i, lab in cell]
    for name, n in (("test_n200", 200), ("test_n300", 300)):
        out += [(f"n{n}-factor", i, lab) for i, lab in list(zip(*load(name)))[:per_cell]]
    for level in ("basic", "full"):
        cell = [(i, lab) for i, lab in test if i.n == 100 and i.level == level][:per_cell]
        out += [(f"n100-{level}", i, lab) for i, lab in cell]
    return out


def run_one(args) -> tuple:
    """Solve one instance with one configuration; returns (row, trajectory)."""
    cell, inst, label, tag, cfg = args
    try:
        res = solve_mip(inst, cfg)
    except Exception as err:  # noqa: BLE001  (solver errors cannot cross processes)
        return {"cell": cell, "instance": inst.name, "config": tag, "status": f"error: {str(err)[:80]}"}, []
    ref = label.objective
    row = {
        "cell": cell, "instance": inst.name, "n": inst.n, "K": inst.K, "level": inst.level, "config": tag,
        "formulation": cfg.formulation, "algorithm": cfg.algorithm, "time_limit": cfg.time_limit,
        "status": res.status, "proven_optimal": res.proven_optimal, "has_solution": res.feasible,
        "objective": res.objective, "reported_objective": res.reported_objective, "bound": res.bound,
        "gap_cplex": res.gap, "objective_ref": ref, "nodes": res.nodes, "runtime": res.runtime,
        "det_ticks": res.det_ticks, "retries": res.retries,
    }  # fmt: skip
    if res.feasible:
        ck = check(inst, res.w, tol=FEAS_TOL)
        traj = res.trajectory
        within = [t for t, obj, *_ in traj if obj <= ref * 1.01]
        row |= {
            "gap_to_ref": (res.objective - ref) / ref,
            "max_violation": ck["max_violation"], "feasible": ck["feasible"],
            "t_first": traj[0][0] if traj else np.nan,
            "t_within_1pct": within[0] if within else np.nan,
            "primal_integral": primal_integral(traj, min(ref, res.objective), cfg.time_limit),
            # "Optimal" status but more than the stopping gap away from the true optimum:
            "false_optimal": bool(res.proven_optimal and (res.objective - ref) / ref > 2 * cfg.mip_gap + 1e-6),
        }
    return row, [list(t) for t in res.trajectory]


def root_gaps(cells: list) -> list:
    """Gap between the optimum and each formulation's continuous relaxation."""
    rows = []
    for cell, inst, label in cells:
        for f in ("bigm", "split", "perspective"):
            rel = solve_relaxation(inst, f)
            rows.append({"cell": cell, "instance": inst.name, "formulation": f, "root_bound": rel.bound,
                         "root_gap": (label.objective - rel.bound) / label.objective, "runtime": rel.runtime})  # fmt: skip
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    add_solver_arg(ap)
    ap.add_argument("--per-cell", type=int, default=10)
    ap.add_argument("--weak-limit", type=float, default=10.0)
    ap.add_argument("--strong-limit", type=float, default=60.0)
    ap.add_argument("--part", default="all", choices=("all", "weak", "strong"))
    a = ap.parse_args()
    use_solver(a)
    cells = pick_instances(a.per_cell)
    print(f"{len(cells)} instances in {len({c for c, *_ in cells})} cells", flush=True)

    weak = {f"{f}-{alg}": MIPConfig(formulation=f, algorithm=alg, time_limit=a.weak_limit, trajectory=True)
            for f in ("bigm", "split") for alg in ("bb", "bc")}  # fmt: skip
    base = MIPConfig(formulation="perspective", time_limit=a.strong_limit, trajectory=True)
    strong = {
        "perspective-bb": replace(base, algorithm="bb"),
        "perspective-bc": base,
        "perspective-bc-gap1%": replace(base, mip_gap=1e-2),
        "perspective-bc-gap5%": replace(base, mip_gap=5e-2),
        # What CPLEX does when left alone: it picks the node strategy and uses its default cone tolerance.
        "perspective-bc-cplexdefault": replace(base, miqcp_strategy=0, qcp_tol=1e-7),
        "perspective-bc-oa": replace(base, miqcp_strategy=2),
    }
    if get_solver() != "cplex":  # these two only change CPLEX-specific settings
        for tag in ("perspective-bc-cplexdefault", "perspective-bc-oa"):
            print(f"{tag}: skipped (CPLEX-only settings)", flush=True)
            del strong[tag]

    if a.part in ("weak", "all"):
        rows, trajectories = [], {}
        jobs = [(cell, inst, lab, tag, cfg) for tag, cfg in weak.items() for cell, inst, lab in cells]
        print(f"weak formulations: {len(jobs)} runs, 4 at a time, limit {a.weak_limit:.0f}s", flush=True)
        with mp.get_context("spawn").Pool(4) as pool:
            for row, traj in pool.imap_unordered(run_one, jobs, chunksize=2):
                rows.append(row)
                trajectories[f"{row['config']}|{row['instance']}"] = traj
        write_rows(rows, "mip_baseline_weak")
        (raw_dir() / "mip_trajectories_weak.json").write_text(json.dumps(trajectories))
    if a.part in ("strong", "all"):
        rows, trajectories = [], {}
        for tag, cfg in strong.items():
            print(f"{tag}: {len(cells)} runs, sequential", flush=True)
            for cell, inst, lab in cells:
                row, traj = run_one((cell, inst, lab, tag, cfg))
                rows.append(row)
                trajectories[f"{tag}|{inst.name}"] = traj
        write_rows(rows, "mip_baseline_strong")
        (raw_dir() / "mip_trajectories_strong.json").write_text(json.dumps(trajectories))
        write_rows(root_gaps(cells), "mip_root_gaps")

        # MIP emphasis: choose on validation instances, as Nair et al. tune their baseline.
        val = [(i, lab) for i, lab in zip(*load("val")) if i.n == 100 and i.level == "factor"][:20]
        emph = []
        for e, name in ((0, "balanced"), (1, "feasibility"), (2, "optimality"), (3, "best bound"), (4, "hidden feasible")):
            for inst, lab in val:
                row, _ = run_one(("val-n100-factor", inst, lab, f"emphasis-{name}", replace(base, emphasis=e, trajectory=False)))
                emph.append(row)
        write_rows(emph, "mip_emphasis")


if __name__ == "__main__":
    main()
