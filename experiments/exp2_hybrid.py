"""Section 3.3 - hybrid optimization: network predictions + CPLEX.

    python -m experiments.exp2_hybrid [--per-set 60]

On 100-asset synthetic test instances and on Nasdaq-100 test instances, all
solved sequentially on one thread:

    coverage sweep   fix-and-solve with 30-100% of the binaries fixed [1]
    trust regions    predict-and-search over (k0, k1) and Delta [2]
    MIP start        CPLEX warm started from the network's portfolio
    learned dive     confidence-ordered fixing on the relaxation [3]
    cascade          accept the solver-free portfolio if its certified gap is
                     below a threshold, otherwise repair it
    flip test        Han et al. Appendix C on portfolios: corrupt m of the
                     reference inclusions and compare fixing with a trust region

Outputs: results/raw/hybrid.csv, results/raw/hybrid_flip.csv
"""

from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np
import torch

from experiments.common import Predictor, add_solver_arg, base_row, load, use_solver, write_rows
from hybrid.methods import (
    SUBMIP,
    cascade,
    fix_and_solve,
    learned_dive,
    predict_and_search,
    predict_qp,
    warm_start,
)
from mip.solver import solve_mip
from neural_network.decode import decode_qp
from stats.metrics import Outcome, evaluate

COVERAGES = (0.3, 0.5, 0.7, 0.9, 1.0)
SEARCH = ((0.8, 0.0), (0.9, 0.5), (1.0, 1.0))  # (share of zeros, share of ones) placed in the trust region
DELTAS = (0, 1, 2, 4, 8)
THRESHOLDS = (0.01, 0.02, 0.05, 0.10)


def _row(inst, lab, dataset, method, out: Outcome, t_nn: float, **extra) -> dict:
    info = {k: v for k, v in out.info.items() if np.isscalar(v) or v is None}
    return base_row(inst, dataset, method, **{"t_solver": out.runtime, "t_nn": t_nn, "t_total": out.runtime + t_nn,
                    "status": out.status, "nodes": out.nodes, **info, **extra, **evaluate(inst, lab, out.w)})  # fmt: skip


def run_set(dataset: str, instances: list, labels: list, model: Predictor) -> tuple:
    rows, flips = [], []
    rng = np.random.default_rng(0)
    for k, (inst, lab) in enumerate(zip(instances, labels)):
        p, w_raw, t_nn = model(inst)
        add = lambda method, out, t=t_nn, **extra: rows.append(_row(inst, lab, dataset, method, out, t, **extra))  # noqa: E731

        res = solve_mip(inst, SUBMIP)
        add("cplex", Outcome(w=res.w, runtime=res.runtime, status=res.status, nodes=res.nodes,
                             info={"proven_optimal": res.proven_optimal}), t=0.0, group="baseline")  # fmt: skip
        for c in COVERAGES:
            out = predict_qp(inst, p) if c == 1.0 else fix_and_solve(inst, p, c)
            add(f"fix {int(100 * c)}%", out, group="coverage", coverage=c)
        for r0, r1 in SEARCH:
            for delta in DELTAS:
                out = predict_and_search(inst, p, r0, r1, delta)
                add(f"search k0={r0:.1f} k1={r1:.1f} D={delta}", out, group="search", r0=r0, r1=r1, delta=delta)
        add("mip start", warm_start(inst, p), group="start")
        # Warm start, stopping at 1%: how fast is a good-enough answer?
        add("mip start (1% gap)", warm_start(inst, p, replace(SUBMIP, mip_gap=1e-2)), group="start")
        res1 = solve_mip(inst, replace(SUBMIP, mip_gap=1e-2))
        add("cplex (1% gap)", Outcome(w=res1.w, runtime=res1.runtime, status=res1.status, nodes=res1.nodes), t=0.0, group="baseline")
        add("learned dive", learned_dive(inst, p), group="dive")
        import time

        t0 = time.perf_counter()
        cand = decode_qp(inst, p, w_raw)
        t_layer = time.perf_counter() - t0
        for th in THRESHOLDS:
            out = cascade(inst, p, cand.w, threshold=th)
            add(f"cascade {int(100 * th)}%", out, t=t_nn + t_layer, group="cascade", threshold=th)

        # Flip test: start from the reference support and corrupt m inclusions.
        held, rest = np.flatnonzero(lab.z > 0.5), np.flatnonzero(lab.z < 0.5)
        for m in (0, 1, 2, 4):
            if m > min(len(held), len(rest)):
                continue
            q = np.where(lab.z > 0.5, 0.99, 0.01)
            if m:
                q[rng.choice(held, m, replace=False)] = 0.01
                q[rng.choice(rest, m, replace=False)] = 0.99
            for name, out in (
                ("fix all", predict_qp(inst, q)),
                ("fix 90%", fix_and_solve(inst, q, 0.9)),
                ("trust region D=2m", predict_and_search(inst, q, 1.0, 1.0, 2 * m)),
            ):
                flips.append(_row(inst, lab, dataset, name, out, 0.0, flipped=m))
        if (k + 1) % 10 == 0:
            print(f"  {dataset}: {k + 1}/{len(instances)}", flush=True)
    return rows, flips


def main() -> None:
    ap = argparse.ArgumentParser()
    add_solver_arg(ap)
    ap.add_argument("--per-set", type=int, default=60)
    a = ap.parse_args()
    use_solver(a)
    torch.set_num_threads(1)
    rows, flips = [], []
    inst, lab = load("test")
    keep = [k for k, i in enumerate(inst) if i.n == 100][: a.per_set]
    r, f = run_set("test (N=100)", [inst[k] for k in keep], [lab[k] for k in keep], Predictor("gnn"))
    rows, flips = rows + r, flips + f
    inst, lab = load("real_test")
    step = max(1, len(inst) // a.per_set)
    keep = list(range(0, len(inst), step))[: a.per_set]
    r, f = run_set("real_test", [inst[k] for k in keep], [lab[k] for k in keep], Predictor("gnn_real"))
    write_rows(rows + r, "hybrid")
    write_rows(flips + f, "hybrid_flip")


if __name__ == "__main__":
    main()
