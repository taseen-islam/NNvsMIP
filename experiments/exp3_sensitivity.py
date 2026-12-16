"""Experiment 3 - conditioning and sensitivity.

    python -m experiments.exp3_sensitivity [--per-cell 25] [--workers 6]

Step 1 (conditioning). 100-asset instances are generated on two ladders:
    loading correlation 0, 0.5, 0.9, 0.98   (collinear factor exposures)
    factor-covariance eigenvalue ratio 3, 30, 300, 3000   (singular values)
Every rung of a ladder uses the same random seeds, so rungs differ only in the knob.

Step 2 (perturbation). Each base instance theta is perturbed three ways
(factor exposures, covariance estimates, exposure targets) at relative sizes
1% and 5%, giving theta'. Both are solved by
    CPLEX            (exact: its change is the sensitivity of the problem itself)
    GNN + QP layer   (the network alone)
    GNN + trust region search (hybrid)

Step 3 (decomposition). For each method M the change of its answer,
    S_M = ||w_M(theta') - w_M(theta)|| / ||w_M(theta)||,
is compared with S_CPLEX. The part of S_M beyond S_CPLEX is error the method
adds; the rest is inherited from the problem. We also record the change in
the names held, objective, feasibility, and the factor-exposure mismatch:
how far the old portfolio w(theta) falls outside the bands of theta'.

Outputs: results/raw/sensitivity.csv (one row per base x perturbation x method)
         results/raw/conditioning.csv (one row per base instance)
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import zlib

import numpy as np
import torch

from data.synthetic import SynthSpec, generate, perturb
from experiments.common import add_solver_arg, label_many, use_solver, write_rows
from mip.formulation import band_slack, check, objective
from stats.metrics import FEAS_TOL, conditioning

CORR_LADDER = (0.0, 0.5, 0.9, 0.98)
COND_LADDER = (3.0, 30.0, 300.0, 3000.0)
KINDS = ("exposures", "covariance", "targets")
EPSILONS = (0.01, 0.05)


def base_instances(per_cell: int) -> list:
    """Paired design: every rung of a ladder uses the same seeds, so its
    instances share all random draws (benchmark, targets, idiosyncratic risk,
    the normal variates behind the loadings) and differ only in the knob."""
    out = []
    for corr in CORR_LADDER:
        spec = SynthSpec(n_assets=100, level="factor", loading_corr=(corr, corr), factor_cond=(10.0, 10.0))
        out += [(f"corr={corr:g}", "loading_corr", corr, generate(spec, 60_000_000 + s, f"sens-corr{corr:g}-{s}"))
                for s in range(per_cell)]  # fmt: skip
    for cond in COND_LADDER:
        spec = SynthSpec(n_assets=100, level="factor", loading_corr=(0.3, 0.3), factor_cond=(cond, cond))
        out += [(f"cond={cond:g}", "factor_cond", cond, generate(spec, 61_000_000 + s, f"sens-cond{cond:g}-{s}"))
                for s in range(per_cell)]  # fmt: skip
    return out


def _methods(inst, model_name: str) -> dict:
    """{method: weights or None} for one instance (runs inside a worker)."""
    from experiments.common import Predictor
    from hybrid.methods import predict_and_search
    from neural_network.decode import decode_qp

    global _PRED
    if "_PRED" not in globals():
        torch.set_num_threads(1)
        _PRED = Predictor(model_name)
    p, w_raw, _ = _PRED(inst)
    out = {"gnn + qp layer": decode_qp(inst, p, w_raw).w, "gnn + search": predict_and_search(inst, p, 0.9, 0.5, 2).w}
    return {"p": p, "w_raw": w_raw, **out}


def _solve_methods(args):
    inst, model_name = args
    try:
        return _methods(inst, model_name)
    except Exception as err:  # noqa: BLE001
        return {"error": str(err)[:200]}


def _delta(w0, w1) -> float:
    return float(np.linalg.norm(w1 - w0) / max(np.linalg.norm(w0), 1e-12))


def main() -> None:
    ap = argparse.ArgumentParser()
    add_solver_arg(ap)
    ap.add_argument("--per-cell", type=int, default=30)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--model", default="gnn")
    a = ap.parse_args()
    use_solver(a)

    cells = base_instances(a.per_cell)
    base, labels, info = label_many([c[3] for c in cells], a.workers, desc="base instances")
    meta = {c[3].name: c[:3] for c in cells}
    generated = {}
    for cell, *_ in cells:
        generated[cell] = generated.get(cell, 0) + 1

    # Perturbed copies, labelled by the reference solver.
    pert, parent = [], {}
    for inst in base:
        for kind in KINDS:
            for eps in EPSILONS:
                p = perturb(inst, kind, eps, seed=zlib.crc32(f"{inst.name}|{kind}|{eps}".encode()))
                pert.append(p)
                parent[p.name] = (inst.name, kind, eps)
    pert_kept, pert_labels, _ = label_many(pert, a.workers, desc="perturbed instances")
    pert_label = {i.name: lab for i, lab in zip(pert_kept, pert_labels)}

    # Network and hybrid answers for every instance, in parallel (no timing here).
    everything = base + pert
    with mp.get_context("spawn").Pool(a.workers) as pool:
        answers = pool.map(_solve_methods, [(i, a.model) for i in everything], chunksize=8)
    answer = {i.name: ans for i, ans in zip(everything, answers)}

    cond_rows, rows = [], []
    base_label = {i.name: lab for i, lab in zip(base, labels)}
    for inst in base:
        cell, ladder, value = meta[inst.name]
        cond_rows.append({"cell": cell, "ladder": ladder, "value": value, "instance": inst.name,
                          "generated_in_cell": generated[cell], **conditioning(inst, base_label[inst.name].w)})  # fmt: skip
    for p in pert:
        name0, kind, eps = parent[p.name]
        cell, ladder, value = meta[name0]
        inst0 = next(i for i in base if i.name == name0)
        lab0, lab1 = base_label[name0], pert_label.get(p.name)
        common = {"cell": cell, "ladder": ladder, "value": value, "instance": name0, "kind": kind, "eps": eps,
                  "perturbed_feasible": lab1 is not None}  # fmt: skip
        sols0 = {"cplex": lab0.w, **{k: v for k, v in answer[name0].items() if k.startswith("gnn")}}
        sols1 = {"cplex": lab1.w if lab1 is not None else None,
                 **{k: v for k, v in answer[p.name].items() if k.startswith("gnn")}}  # fmt: skip
        for method, w0 in sols0.items():
            w1 = sols1.get(method)
            row = {**common, "method": method, "found_base": w0 is not None, "found_pert": w1 is not None}
            if w0 is not None:
                # The old portfolio under the new inputs: exposure mismatch in loading standard deviations.
                slack = np.abs(band_slack(p, w0)) / np.maximum(p.A.std(axis=1), 1e-12)
                row |= {"mismatch": float(slack.max()), "old_still_feasible": check(p, w0, tol=FEAS_TOL)["feasible"],
                        "gap_base": (objective(inst0, w0) - lab0.objective) / lab0.objective,
                        "E_w_base": _delta(lab0.w, w0)}  # fmt: skip
            if w0 is not None and w1 is not None:
                row |= {
                    "delta_w": _delta(w0, w1),
                    "names_changed": float(np.sum((w0 > 1e-7) != (w1 > 1e-7))) / 2,
                    "delta_objective": abs(objective(p, w1) - objective(inst0, w0)) / objective(inst0, w0),
                    "feasible_pert": check(p, w1, tol=FEAS_TOL)["feasible"],
                }
                if lab1 is not None:
                    row |= {"gap_pert": (objective(p, w1) - lab1.objective) / lab1.objective, "E_w_pert": _delta(lab1.w, w1)}
            rows.append(row)
        # Raw network outputs: how much do the predictions themselves move?
        a0, a1 = answer[name0], answer[p.name]
        if "p" in a0 and "p" in a1:
            rows.append({**common, "method": "gnn raw outputs", "found_base": True, "found_pert": True,
                         "delta_w": _delta(a0["w_raw"], a1["w_raw"]),
                         "names_changed": float(np.sum((a0["p"] > 0.5) != (a1["p"] > 0.5))) / 2,
                         "delta_p": float(np.abs(a1["p"] - a0["p"]).max())})  # fmt: skip
    write_rows(cond_rows, "conditioning")
    write_rows(rows, "sensitivity")


if __name__ == "__main__":
    main()
