"""Experiments 1 and 2 - approximation accuracy and constraint satisfaction.

    python -m experiments.exp1_accuracy [--limit 0]

Every network x decoder combination is scored on the in-distribution test set
against the CPLEX reference: relative weight error E_w, discrete decision
accuracy, support F1, objective gap, each constraint residual and whether all
constraints hold. Two non-learned heuristics give the bar a learned method has
to clear. The MLP only handles 100-asset instances.

Outputs: results/raw/accuracy.csv (one row per instance x method)
"""

from __future__ import annotations

import argparse

import torch

from experiments.common import Predictor, add_solver_arg, base_row, load, use_solver, write_rows
from hybrid.methods import bench_topk, relax_round
from neural_network.decode import decode_project, decode_qp, decode_raw, decode_sample
from stats.metrics import evaluate

RAW_MODELS = ("mlp", "gnn_n100", "gnn", "gnn_penalty", "gnn_lagrangian", "gnn_optlabel", "gnn_relax")
DECODED_MODELS = ("mlp", "gnn", "gnn_lagrangian", "gnn_optlabel", "gnn_relax")


def main() -> None:
    ap = argparse.ArgumentParser()
    add_solver_arg(ap)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    use_solver(a)
    torch.set_num_threads(1)
    instances, labels = load("test")
    if a.limit:
        instances, labels = instances[: a.limit], labels[: a.limit]
    models = {m: Predictor(m) for m in RAW_MODELS}
    rows = []
    for k, (inst, lab) in enumerate(zip(instances, labels)):
        for name, fn in (("heuristic: top-K benchmark + QP", bench_topk), ("heuristic: relaxation rounding + QP", relax_round)):
            out = fn(inst)
            rows.append(base_row(inst, "test", name, family="heuristic", **evaluate(inst, lab, out.w)))
        for m, pred in models.items():
            if not pred.supports(inst):
                continue
            p, w, _ = pred(inst)
            d = decode_raw(inst, p, w)
            rows.append(base_row(inst, "test", f"{m} / raw", family="raw", model=m, decoder="raw", **evaluate(inst, lab, d.w, d.z)))
            if m not in DECODED_MODELS:
                continue
            d = decode_project(inst, p, w)
            rows.append(base_row(inst, "test", f"{m} / project", family="architecture", model=m, decoder="project",
                                 **evaluate(inst, lab, d.w)))  # fmt: skip
            d = decode_qp(inst, p, w)
            cold = decode_qp(inst, p, w, warm_start=False)
            rows.append(base_row(inst, "test", f"{m} / qp", family="layer", model=m, decoder="qp",
                                 admm_iterations=d.iterations, admm_iterations_cold=cold.iterations,
                                 **evaluate(inst, lab, d.w)))  # fmt: skip
            d = decode_sample(inst, p, w, n_samples=16, seed=k)
            rows.append(base_row(inst, "test", f"{m} / sample", family="layer", model=m, decoder="sample",
                                 candidates=d.candidates, **evaluate(inst, lab, d.w)))  # fmt: skip
        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{len(instances)}", flush=True)
    write_rows(rows, "accuracy")


if __name__ == "__main__":
    main()
