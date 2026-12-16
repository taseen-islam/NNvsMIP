"""Experiment 4 - run time and generalization.

    python -m experiments.exp4_runtime [--scale 1.0]

Every headline method is run, sequentially and on one thread, on
    test             in-distribution, 50 and 100 names, three constraint levels
    test_n200/n300   universes two and three times larger than any in training
    ood_collinear    factor loadings with correlation 0.85-0.98
    ood_cardinality  K between 32% and 45% of the universe (training: 10-30%)
    ood_regime       doubled volatilities, concentrated benchmark, ill-conditioned factors
    real_test        Nasdaq-100 instances after the training period

Methods
    CPLEX            perspective branch-and-cut at 0.01%, 1% and 5% stopping gaps
    heuristics       top-K benchmark + QP, relaxation rounding + QP
    network only     GNN with projection, QP layer, and sampled QP layer; MLP + QP layer
    hybrid           GNN + CPLEX QP, fix-and-solve (50%, 70%), trust-region search,
                     MIP start, cascade (5% certificate)
    "gnn-relax"      the GNN that reads the continuous relaxation (its one convex
                     solve is included in the time)

On real_test the GNN fine-tuned on Nasdaq-100 data and the GNNs trained on
synthetic data only are all evaluated.

Time is wall clock for the whole method: encoding, the forward pass, decoding,
model construction and optimisation.

Outputs: results/raw/runtime.csv
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace

import numpy as np
import torch

from experiments.common import Predictor, add_solver_arg, base_row, load, use_solver, write_rows
from hybrid.methods import (
    SUBMIP,
    bench_topk,
    cascade,
    fix_and_solve,
    predict_and_search,
    predict_qp,
    relax_round,
    warm_start,
)
from mip.solver import solve_mip
from neural_network.decode import decode_project, decode_qp, decode_sample
from stats.metrics import Outcome, evaluate

SETS = {  # dataset -> number of instances at scale 1
    "test": 150, "test_n200": 40, "test_n300": 40, "ood_collinear": 50, "ood_cardinality": 50,
    "ood_regime": 50, "real_test": 100,
}  # fmt: skip


def _timed(fn, *args, **kw) -> tuple:
    t0 = time.perf_counter()
    out = fn(*args, **kw)
    return out, time.perf_counter() - t0


def run_instance(dataset: str, inst, lab, models: dict, seed: int) -> list:
    rows = []

    def add(method: str, family: str, w, seconds: float, **extra) -> None:
        rows.append(base_row(inst, dataset, method, family=family, seconds=seconds, **extra, **evaluate(inst, lab, w)))

    for gap, tag in ((1e-4, "cplex (0.01% gap)"), (1e-2, "cplex (1% gap)"), (5e-2, "cplex (5% gap)")):
        res = solve_mip(inst, replace(SUBMIP, mip_gap=gap))
        add(tag, "mip", res.w, res.runtime, nodes=res.nodes, proven_optimal=res.proven_optimal, retries=res.retries)
    for name, fn in (("top-K benchmark + QP", bench_topk), ("relaxation rounding + QP", relax_round)):
        out = fn(inst)
        add(name, "heuristic", out.w, out.runtime)

    for tag, (pred, with_hybrids) in models.items():
        if not pred.supports(inst):
            continue
        p, w_raw, t_nn = pred(inst)
        if tag == "mlp":
            d, t = _timed(decode_qp, inst, p, w_raw)
            add("mlp + qp layer", "nn", d.w, t_nn + t)
            continue
        d, t = _timed(decode_project, inst, p, w_raw)
        add(f"{tag} + projection", "nn", d.w, t_nn + t)
        d, t_layer = _timed(decode_qp, inst, p, w_raw)
        add(f"{tag} + qp layer", "nn", d.w, t_nn + t_layer, admm_iterations=d.iterations)
        candidate = d.w
        d, t = _timed(decode_sample, inst, p, w_raw, n_samples=16, seed=seed)
        add(f"{tag} + qp layer (16 samples)", "nn", d.w, t_nn + t)
        out: Outcome = fix_and_solve(inst, p, 0.7)
        add(f"{tag} + fix 70%", "hybrid", out.w, t_nn + out.runtime, nodes=out.nodes)
        if not with_hybrids:
            continue
        hybrids = (
            (f"{tag} + cplex qp", lambda: predict_qp(inst, p)),
            (f"{tag} + fix 50%", lambda: fix_and_solve(inst, p, 0.5)),
            (f"{tag} + search", lambda: predict_and_search(inst, p, 0.9, 0.5, 2)),
            (f"{tag} + mip start", lambda: warm_start(inst, p)),
        )
        for name, fn in hybrids:
            out = fn()
            add(name, "hybrid", out.w, t_nn + out.runtime, nodes=out.nodes)
        out = cascade(inst, p, candidate, threshold=0.05)
        add(f"{tag} + cascade", "hybrid", out.w, t_nn + t_layer + out.runtime, nodes=out.nodes, path=out.info.get("path"))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    add_solver_arg(ap)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    use_solver(a)
    torch.set_num_threads(1)
    gnn, mlp, gnn_real, gnn_relax = Predictor("gnn"), Predictor("mlp"), Predictor("gnn_real"), Predictor("gnn_relax")
    rows = []
    for dataset, count in SETS.items():
        if a.only and dataset not in a.only.split(","):
            continue
        instances, labels = load(dataset)
        count = max(1, int(round(count * a.scale)))
        if dataset == "test":  # equal numbers per (size, level) cell
            cells: dict = {}
            for k, i in enumerate(instances):
                cells.setdefault((i.n, i.level), []).append(k)
            keep = sorted(k for ks in cells.values() for k in ks[: max(1, count // len(cells))])
        else:
            keep = list(np.linspace(0, len(instances) - 1, min(count, len(instances))).astype(int))
        # tag -> (predictor, also run the full set of hybrids?)
        if dataset == "real_test":
            models = {"gnn (real)": (gnn_real, True), "gnn": (gnn, False), "gnn-relax": (gnn_relax, False)}
        else:
            models = {"gnn": (gnn, True), "gnn-relax": (gnn_relax, False), "mlp": (mlp, False)}
        t0 = time.perf_counter()
        for j, k in enumerate(keep):
            rows += run_instance(dataset, instances[k], labels[k], models, seed=k)
            if (j + 1) % 25 == 0:
                print(f"  {dataset}: {j + 1}/{len(keep)}  [{time.perf_counter() - t0:.0f}s]", flush=True)
        write_rows(rows, "runtime")


if __name__ == "__main__":
    main()
