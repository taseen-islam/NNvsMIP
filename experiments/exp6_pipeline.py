"""Follow-up to Section 3.3: GNN + QP layer, a certificate, then fix-and-solve.

    caffeinate -i python -m experiments.exp6_pipeline [--only test,real_test]

On the same instances as experiment 4, compares CPLEX, the network with the QP
layer, plain fix-and-solve, the cascade with a trust-region repair (as in
experiment 2), and `hybrid.methods.cascade_fix` at several acceptance
thresholds and coverages (and, with --certified, the verified variant with
the relaxation bound against the flipped-region certificate). Every method is timed end to end on one thread,
including the network and the QP layer where they are used.

Output: results/raw/pipeline_<dataset>.csv (one file per dataset, so the
datasets can run as parallel processes)
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from experiments.common import Predictor, add_solver_arg, base_row, load, use_solver, write_rows
from experiments.exp4_runtime import SETS
from hybrid.methods import SUBMIP, cascade, cascade_fix, fix_and_solve
from mip.solver import solve_mip
from mip.formulation import objective
from dataclasses import replace
from neural_network.decode import decode_qp, decode_sample
from stats.metrics import evaluate

DATASETS = ("test", "test_n200", "test_n300", "real_test")
VARIANTS = [(0.01, 0.7), (0.02, 0.7), (0.05, 0.7), (0.05, 0.5)]  # (acceptance threshold, coverage)


def pick(dataset: str, instances: list) -> list:
    """The instances experiment 4 used (same rule, same order)."""
    count = SETS[dataset]
    if dataset == "test":
        cells: dict = {}
        for k, i in enumerate(instances):
            cells.setdefault((i.n, i.level), []).append(k)
        return sorted(k for ks in cells.values() for k in ks[: max(1, count // len(cells))])
    return list(np.linspace(0, len(instances) - 1, min(count, len(instances))).astype(int))


def run_verified(dataset: str) -> None:
    """Second pass: the verified variant (checks the repaired portfolio against the bound)."""
    torch.set_num_threads(1)
    pred = Predictor("gnn_real" if dataset == "real_test" else "gnn")
    instances, labels = load(dataset)
    rows = []
    for k in pick(dataset, instances):
        inst, lab = instances[k], labels[k]
        p, w_raw, t_nn = pred(inst)
        t0 = time.perf_counter()
        cand = decode_qp(inst, p, w_raw).w
        t_layer = t_nn + time.perf_counter() - t0
        for th in (0.02, 0.05):
            out = cascade_fix(inst, p, cand, threshold=th, coverage=0.7, verify=True)
            rows.append(base_row(inst, dataset, f"cascade {int(100 * th)}%, fix 70% repair, verified",
                                 seconds=t_layer + out.runtime, path=out.info.get("path"), threshold=th, coverage=0.7,
                                 **evaluate(inst, lab, out.w)))  # fmt: skip
    write_rows(rows, f"pipeline_verified_{dataset}")


def run_sampled(dataset: str) -> None:
    """Third pass: the candidate is the best of 16 sampled supports instead of the top-K support."""
    torch.set_num_threads(1)
    pred = Predictor("gnn_real" if dataset == "real_test" else "gnn")
    instances, labels = load(dataset)
    rows = []
    for k in pick(dataset, instances):
        inst, lab = instances[k], labels[k]
        p, w_raw, t_nn = pred(inst)
        t0 = time.perf_counter()
        cand = decode_sample(inst, p, w_raw, n_samples=16, seed=k).w
        t_layer = t_nn + time.perf_counter() - t0
        rows.append(base_row(inst, dataset, "gnn + qp layer (16 samples)", seconds=t_layer, **evaluate(inst, lab, cand)))
        for th, verify in ((0.01, False), (0.05, False), (0.02, True), (0.05, True)):
            out = cascade_fix(inst, p, cand, threshold=th, coverage=0.7, verify=verify)
            name = f"16 samples, cascade {int(100 * th)}%, fix 70% repair" + (", verified" if verify else "")
            rows.append(base_row(inst, dataset, name, seconds=t_layer + out.runtime, path=out.info.get("path"),
                                 threshold=th, coverage=0.7, **evaluate(inst, lab, out.w)))  # fmt: skip
    write_rows(rows, f"pipeline_sampled_{dataset}")


def run_certified(dataset: str) -> None:
    """Fourth pass: the verified 16-sample pipeline with the relaxation bound and
    with the flipped-region certificate, timed end to end in the same run."""
    torch.set_num_threads(1)
    pred = Predictor("gnn_real" if dataset == "real_test" else "gnn")
    instances, labels = load(dataset)
    rows = []
    for k in pick(dataset, instances):
        inst, lab = instances[k], labels[k]
        p, w_raw, t_nn = pred(inst)
        t0 = time.perf_counter()
        cand = decode_sample(inst, p, w_raw, n_samples=16, seed=k).w
        t_layer = t_nn + time.perf_counter() - t0
        for th in (0.01, 0.02, 0.05):
            for cert, tag in (("relax", "relaxation"), ("flipped", "flipped-region")):
                out = cascade_fix(inst, p, cand, threshold=th, coverage=0.7, verify=True, certificate=cert)
                bnd = out.info.get("certificate_bound", out.info.get("bound"))
                rows.append(base_row(inst, dataset, f"16 samples, cascade {int(100 * th)}%, verified, {tag} certificate",
                                     seconds=t_layer + out.runtime, path=out.info.get("path"), threshold=th,
                                     coverage=0.7, certificate=cert, certificate_bound=bnd,
                                     **evaluate(inst, lab, out.w)))  # fmt: skip
    write_rows(rows, f"pipeline_certified_{dataset}")


SWEEP = (0.0001, 0.001, 0.0025, 0.005, 0.01, 0.05)


def run_sweep(dataset: str) -> None:
    """Fifth pass: the unverified 16-sample pipeline over a range of acceptance thresholds."""
    torch.set_num_threads(1)
    pred = Predictor("gnn_real" if dataset == "real_test" else "gnn")
    instances, labels = load(dataset)
    rows = []
    for k in pick(dataset, instances):
        inst, lab = instances[k], labels[k]
        p, w_raw, t_nn = pred(inst)
        t0 = time.perf_counter()
        cand = decode_sample(inst, p, w_raw, n_samples=16, seed=k).w
        t_layer = t_nn + time.perf_counter() - t0
        for th in SWEEP:
            out = cascade_fix(inst, p, cand, threshold=th, coverage=0.7)
            rows.append(base_row(inst, dataset, f"sweep: 16 samples, cascade {100 * th:g}%, fix 70% repair",
                                 seconds=t_layer + out.runtime, t_layer=t_layer, path=out.info.get("path"),
                                 threshold=th, coverage=0.7, **evaluate(inst, lab, out.w)))  # fmt: skip
    write_rows(rows, f"pipeline_sweep_{dataset}")


GRID_THRESHOLDS = (0.0001, 0.001, 0.005, 0.01)
GRID_COVERAGES = (0.3, 0.5, 0.7, 0.8, 0.9)


def run_relax_grid(dataset: str, thresholds: tuple = GRID_THRESHOLDS, coverages: tuple = GRID_COVERAGES,
                   out: str = "pipeline_relaxgrid") -> None:  # fmt: skip
    """Sixth pass: the unverified pipeline with the GNN-relax 16-sample candidate,
    over acceptance thresholds x fix-and-solve coverages, with CPLEX timed in the same run.

    The pipeline is deterministic given the candidate: it accepts when the
    candidate's certified gap is within the threshold, and otherwise runs the
    repair, which does not depend on the threshold. So the relaxation and each
    coverage's repair are run once per instance, and each (threshold, coverage)
    row is assembled from them: time = network + relaxation + QP layer, plus
    the repair's time when the candidate is not accepted. The relaxation is
    solved once, inside the network's inference, and reused by the cascade.
    """
    torch.set_num_threads(1)
    pred = Predictor("gnn_relax")
    instances, labels = load(dataset)
    rows = []
    t_start = time.perf_counter()
    for j, k in enumerate(pick(dataset, instances)):
        inst, lab = instances[k], labels[k]
        ref = solve_mip(inst, replace(SUBMIP, mip_gap=1e-4))
        rows.append(base_row(inst, dataset, "cplex (0.01% gap)", seconds=ref.runtime, **evaluate(inst, lab, ref.w)))
        p, w_raw, t_nn = pred(inst)
        rel = pred.relaxations[inst.name]
        t0 = time.perf_counter()
        cand = decode_sample(inst, p, w_raw, n_samples=16, seed=k).w
        t_layer = t_nn + time.perf_counter() - t0
        rows.append(base_row(inst, dataset, "gnn-relax + qp layer (16 samples)", seconds=t_layer, t_layer=t_layer,
                             **evaluate(inst, lab, cand)))  # fmt: skip
        cert = np.inf
        if cand is not None and rel.feasible:
            obj = objective(inst, cand)
            cert = (obj - rel.bound) / obj
        accepted = evaluate(inst, lab, cand) if cand is not None else None
        for c in coverages:
            rep = cascade_fix(inst, p, cand, threshold=-np.inf, coverage=c, relaxation=rel)
            repaired = evaluate(inst, lab, rep.w)
            for th in thresholds:
                acc = cert <= th
                rows.append(base_row(inst, dataset, f"relax grid: 16 samples, cascade {100 * th:g}%, fix {round(100 * c)}% repair",
                                     seconds=t_layer + (0.0 if acc else rep.runtime), t_layer=t_layer,
                                     t_repair=rep.runtime, path="accept" if acc else rep.info.get("path"),
                                     certified_gap=cert, threshold=th, coverage=c,
                                     **(accepted if acc else repaired)))  # fmt: skip
        if (j + 1) % 10 == 0:
            print(f"  {dataset}: {j + 1}  [{time.perf_counter() - t_start:.0f}s]", flush=True)
    write_rows(rows, f"{out}_{dataset}")


RELAX_CERT = [("", False, "relax"), (", verified, relaxation certificate", True, "relax"),
              (", verified, flipped-region certificate", True, "flipped")]  # (name suffix, verify, certificate)


def run_relax_certified(dataset: str) -> None:
    """Seventh pass: the GNN-relax 16-sample, 1%, fix-70% pipeline unverified and
    verified with each certificate, with CPLEX timed in the same run.

    The candidate and timing follow `run_relax_grid` (the network's relaxation
    is reused by the cascade and counted once, in the network's time); the
    verification follows `run_certified`.
    """
    torch.set_num_threads(1)
    pred = Predictor("gnn_relax")
    instances, labels = load(dataset)
    rows = []
    t_start = time.perf_counter()
    for j, k in enumerate(pick(dataset, instances)):
        inst, lab = instances[k], labels[k]
        ref = solve_mip(inst, replace(SUBMIP, mip_gap=1e-4))
        rows.append(base_row(inst, dataset, "cplex (0.01% gap)", seconds=ref.runtime, **evaluate(inst, lab, ref.w)))
        p, w_raw, t_nn = pred(inst)
        rel = pred.relaxations[inst.name]
        t0 = time.perf_counter()
        cand = decode_sample(inst, p, w_raw, n_samples=16, seed=k).w
        t_layer = t_nn + time.perf_counter() - t0
        for suffix, verify, cert in RELAX_CERT:
            out = cascade_fix(inst, p, cand, threshold=0.01, coverage=0.7, verify=verify, certificate=cert,
                              relaxation=rel)
            rows.append(base_row(inst, dataset, "relax cert: 16 samples, cascade 1%, fix 70% repair" + suffix,
                                 seconds=t_layer + out.runtime, t_layer=t_layer, t_repair=out.runtime,
                                 path=out.info.get("path"), threshold=0.01, coverage=0.7,
                                 certificate=cert if verify else "", verified=verify,
                                 certificate_bound=out.info.get("certificate_bound", out.info.get("bound")),
                                 **evaluate(inst, lab, out.w)))  # fmt: skip
        if (j + 1) % 10 == 0:
            print(f"  {dataset}: {j + 1}  [{time.perf_counter() - t_start:.0f}s]", flush=True)
    write_rows(rows, f"pipeline_relaxcert_{dataset}")


def run(dataset: str) -> None:
    torch.set_num_threads(1)
    pred = Predictor("gnn_real" if dataset == "real_test" else "gnn")
    instances, labels = load(dataset)
    rows = []
    t_start = time.perf_counter()
    for j, k in enumerate(pick(dataset, instances)):
        inst, lab = instances[k], labels[k]

        def add(method, w, seconds, **extra):
            rows.append(base_row(inst, dataset, method, seconds=seconds, **extra, **evaluate(inst, lab, w)))

        for gap, tag in ((1e-4, "cplex (0.01% gap)"), (1e-2, "cplex (1% gap)")):
            res = solve_mip(inst, replace(SUBMIP, mip_gap=gap))
            add(tag, res.w, res.runtime)
        p, w_raw, t_nn = pred(inst)
        t0 = time.perf_counter()
        cand = decode_qp(inst, p, w_raw).w
        t_layer = t_nn + time.perf_counter() - t0
        add("gnn + qp layer", cand, t_layer)
        for c in (0.5, 0.7):
            out = fix_and_solve(inst, p, c)
            add(f"gnn + fix {int(100 * c)}%", out.w, t_nn + out.runtime)
        out = cascade(inst, p, cand, threshold=0.05)
        add("cascade 5%, trust-region repair", out.w, t_layer + out.runtime, path=out.info.get("path"))
        for th, c in VARIANTS:
            out = cascade_fix(inst, p, cand, threshold=th, coverage=c)
            add(f"cascade {int(100 * th)}%, fix {int(100 * c)}% repair", out.w, t_layer + out.runtime,
                path=out.info.get("path"), threshold=th, coverage=c)  # fmt: skip
        if (j + 1) % 25 == 0:
            print(f"  {dataset}: {j + 1}  [{time.perf_counter() - t_start:.0f}s]", flush=True)
    write_rows(rows, f"pipeline_{dataset}")


def main() -> None:
    ap = argparse.ArgumentParser()
    add_solver_arg(ap)
    ap.add_argument("--only", default=",".join(DATASETS))
    ap.add_argument("--verified", action="store_true", help="run only the verified variant")
    ap.add_argument("--sampled", action="store_true", help="run only the 16-sample variants")
    ap.add_argument("--sweep", action="store_true", help="run only the threshold sweep of the 16-sample pipeline")
    ap.add_argument("--certified", action="store_true", help="run only the relaxation vs flipped-region certificate pass")
    ap.add_argument("--relax-grid", action="store_true",
                    help="run only the GNN-relax threshold x coverage grid (use with --only test_n200,test_n300)")
    ap.add_argument("--relax-pipeline", action="store_true",
                    help="run only the GNN-relax 16-sample, 1%%, fix-70%% pipeline (use with --only test,real_test)")
    ap.add_argument("--relax-certified", action="store_true",
                    help="run only the GNN-relax 16-sample, 1%%, fix-70%% pipeline, unverified and verified with each certificate")
    a = ap.parse_args()
    use_solver(a)
    for dataset in a.only.split(","):
        if a.relax_certified:
            run_relax_certified(dataset)
            continue
        if a.relax_pipeline:
            run_relax_grid(dataset, thresholds=(0.01,), coverages=(0.7,), out="pipeline_relaxpipe")
            continue
        (run_relax_grid if a.relax_grid else run_sweep if a.sweep else run_certified if a.certified else run_sampled if a.sampled else run_verified if a.verified else run)(dataset)


if __name__ == "__main__":
    main()
