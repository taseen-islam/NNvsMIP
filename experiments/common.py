"""Paths, dataset definitions and the reference labeller shared by the experiments."""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mip.cplex_solver import REFERENCE, solve_mip, solve_relaxation, solve_support_qp  # noqa: E402
from mip.formulation import Instance, Label, load_dataset, pool_marginals, save_dataset  # noqa: E402

RESULTS = ROOT / "results"
RAW = RESULTS / "raw"  # one CSV per experiment, one row per (instance, method)
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
MODELS = RESULTS / "models"
INSTANCES = ROOT / "data" / "cache" / "instances"
for _d in (RAW, TABLES, FIGURES, MODELS, INSTANCES):
    _d.mkdir(parents=True, exist_ok=True)

MIXED = {"basic": 0.2, "factor": 0.6, "full": 0.2}
TRAIN_END = "2025-06-30"  # real data: instances up to here train, later ones test

# Synthetic datasets: name -> arguments of data.synthetic.generate_many.
SYNTHETIC = {
    # In-distribution: 50 and 100 names, all three constraint levels.
    "train": dict(n=4000, sizes=[50, 100], levels=MIXED, seed=1_000_000),
    "val": dict(n=400, sizes=[50, 100], levels=MIXED, seed=2_000_000),
    "test": dict(n=400, sizes=[50, 100], levels=MIXED, seed=3_000_000),
    # Larger universes than any seen in training (the Community Edition caps N at 300).
    "test_n200": dict(n=60, sizes=[200], levels="factor", seed=4_000_000),
    "test_n300": dict(n=60, sizes=[300], levels="factor", seed=5_000_000),
    # Shifted distributions at N = 100.
    "ood_collinear": dict(n=100, sizes=[100], levels="factor", seed=6_000_000, loading_corr=(0.85, 0.98)),
    "ood_cardinality": dict(n=100, sizes=[100], levels="factor", seed=7_000_000, k_frac=(0.32, 0.45)),
    "ood_regime": dict(n=100, sizes=[100], levels="factor", seed=8_000_000, vol_scale=2.0,
                       cap_sigma=(1.4, 2.0), factor_cond=(30.0, 300.0)),
}  # fmt: skip


def label_instance(inst: Instance) -> Label | None:
    """Reference solution: perspective branch-and-cut to a 1e-6 gap, then the
    weights are re-solved on the optimal support so they are exact. Returns
    None when the instance is infeasible."""
    res = solve_mip(inst, REFERENCE)
    if not res.feasible:
        return None
    pol = solve_support_qp(inst, res.z > 0.5)
    w, obj = (pol.w, pol.objective) if pol.feasible and pol.objective <= res.objective + 1e-9 else (res.w, res.objective)
    pool = [(o, z) for o, z in res.pool] or [(obj, res.z.astype(np.int8))]
    pool[0] = (obj, pool[0][1])
    gap = max(0.0, (obj - res.bound) / max(abs(obj), 1e-12))
    rel = solve_relaxation(inst)
    return Label(
        relax_z=rel.z if rel.feasible else None, relax_w=rel.w if rel.feasible else None,
        relax_bound=rel.bound if rel.feasible else float("nan"),
        w=w, z=(res.z > 0.5).astype(np.int8), objective=obj, bound=res.bound, gap=gap, status=res.status,
        proven_optimal=res.proven_optimal, runtime=res.runtime, nodes=res.nodes, pool=pool,
        marginals=pool_marginals(pool, obj), retries=res.retries,
    )  # fmt: skip


def _label_safe(inst: Instance):
    """label_instance for worker processes: CPLEX exceptions hold C pointers
    and cannot be pickled, so errors travel back as text."""
    try:
        return label_instance(inst), None
    except Exception as err:  # noqa: BLE001
        return None, f"{inst.name}: {type(err).__name__}: {str(err).strip()[:200]}"


def label_many(instances: list, workers: int | None = None, desc: str = "") -> tuple[list, list, dict]:
    """Label instances in parallel. Infeasible instances are dropped.

    Labelling time is not a benchmark (several CPLEX processes share the
    machine); the run-time experiments re-solve sequentially.
    """
    workers = workers or max(1, min(8, (os.cpu_count() or 2) - 2))
    t0 = time.perf_counter()
    if workers == 1:
        out = [_label_safe(i) for i in instances]
    else:
        with mp.get_context("spawn").Pool(workers) as pool:
            out = pool.map(_label_safe, instances, chunksize=4)
    labels = [lab for lab, _ in out]
    errors = [e for _, e in out if e]
    for e in errors[:5]:
        print("  solver error:", e, flush=True)
    keep = [(i, lab) for i, lab in zip(instances, labels) if lab is not None]
    info = {
        "generated": len(instances), "feasible": len(keep), "errors": len(errors),
        "proven_optimal": int(sum(lab.proven_optimal for _, lab in keep)),
        "numerical_retries": int(sum(lab.retries > 0 for _, lab in keep)),
        "label_seconds": time.perf_counter() - t0,
    }  # fmt: skip
    print(f"  {desc}: {info['feasible']}/{info['generated']} feasible, "
          f"{info['proven_optimal']} proven optimal, {info['label_seconds']:.0f}s", flush=True)  # fmt: skip
    return [i for i, _ in keep], [lab for _, lab in keep], info


def _relax_one(inst: Instance):
    try:
        rel = solve_relaxation(inst)
        return (rel.z, rel.w, rel.bound) if rel.feasible else None
    except Exception:  # noqa: BLE001
        return None


def add_relaxations(name: str, workers: int | None = None) -> int:
    """Fill in the relaxation solution of labels that lack it (datasets labelled
    before the relaxation was stored). Returns how many were added."""
    path = dataset_path(name)
    ds = load_dataset(path)
    todo = [k for k, lab in enumerate(ds["labels"]) if getattr(lab, "relax_z", None) is None]
    if not todo:
        return 0
    workers = workers or max(1, min(8, (os.cpu_count() or 2) - 2))
    with mp.get_context("spawn").Pool(workers) as pool:
        out = pool.map(_relax_one, [ds["instances"][k] for k in todo], chunksize=8)
    for k, r in zip(todo, out):
        if r is not None:
            ds["labels"][k].relax_z, ds["labels"][k].relax_w, ds["labels"][k].relax_bound = r
    save_dataset(path, ds["instances"], ds["labels"], ds["info"])
    return len(todo)


def dataset_path(name: str) -> Path:
    return INSTANCES / f"{name}.pkl"


def load(name: str) -> tuple[list, list]:
    """(instances, labels) of a stored dataset."""
    ds = load_dataset(dataset_path(name))
    return ds["instances"], ds["labels"]


def write_rows(rows: list, name: str) -> Path:
    """Save experiment rows (list of dicts) to results/raw/<name>.csv."""
    import pandas as pd

    path = RAW / f"{name}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"wrote {path.relative_to(ROOT)} ({len(rows)} rows)", flush=True)
    return path


# ---- network predictions --------------------------------------------------- #
class Predictor:
    """A trained network with timed, cached single-instance inference on one CPU thread.

    A cached prediction is reused only for the very same instance object. A name is not
    enough: in the backtest, instances of one date share a name but can differ in `w_prev`.
    """

    def __init__(self, name: str):
        import torch

        from neural_network.train import load_model

        torch.set_num_threads(1)
        self.name = name
        self.model, self.cfg, self.history = load_model(MODELS / f"{name}.pt")
        self._cache: dict = {}
        self.relaxations: dict = {}  # instance name -> relaxation result, for networks that read it

    def supports(self, inst: Instance) -> bool:
        return self.cfg.model != "mlp" or inst.n == self.cfg.n_assets

    def __call__(self, inst: Instance) -> tuple:
        """(inclusion probabilities, raw weights, seconds for encoding + forward pass)."""
        hit = self._cache.get(inst.name)
        if hit is None or hit[0] is not inst:
            from neural_network.features import encode
            from neural_network.train import predict

            t0 = time.perf_counter()
            rel = None
            if self.cfg.relax_features:  # one convex solve, counted in the inference time
                r = solve_relaxation(inst)
                self.relaxations[inst.name] = r
                rel = (r.z, r.w) if r.feasible else None
            p, w = predict(self.model, inst, encode(inst, rel))
            hit = self._cache[inst.name] = (inst, p, w, time.perf_counter() - t0)
        return hit[1:]


def base_row(inst: Instance, dataset: str, method: str, **extra) -> dict:
    return {"dataset": dataset, "instance": inst.name, "n": inst.n, "K": inst.K, "level": inst.level,
            "source": inst.meta.get("source", ""), "method": method, **extra}  # fmt: skip
