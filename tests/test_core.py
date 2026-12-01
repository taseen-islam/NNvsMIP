"""Correctness checks of the numerical core. Run with

    python -m tests.test_core

Each check compares two independent computations of the same quantity.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.synthetic import SynthSpec, generate, project_box_simplex  # noqa: E402
from mip.cplex_solver import MIPConfig, solve_mip, solve_relaxation, solve_support_qp  # noqa: E402
from mip.formulation import OBJ_SCALE, check, objective  # noqa: E402
from neural_network.qp_layer import solve_supports  # noqa: E402


def _instances(n=30, seeds=(0, 1, 2)):
    for level in ("basic", "factor", "full"):
        for seed in seeds:
            yield generate(SynthSpec(n_assets=n, level=level), seed=seed)


def test_objective_matches_dense_covariance():
    for inst in _instances():
        w = np.random.default_rng(0).dirichlet(np.ones(inst.n))
        x = w - inst.b
        assert np.isclose(objective(inst, w), OBJ_SCALE * x @ inst.Sigma @ x, rtol=1e-10)
        assert np.allclose(inst.Sigma, inst.B @ inst.Sigma_f @ inst.B.T + np.diag(inst.d), atol=1e-12)


def test_formulations_and_algorithms_agree():
    """Big-M, split and perspective models, under branch-and-bound and
    branch-and-cut, must reach the same optimal value."""
    for inst in _instances():
        values = []
        for f in ("bigm", "split", "perspective"):
            for alg in ("bb", "bc"):
                res = solve_mip(inst, MIPConfig(formulation=f, algorithm=alg, time_limit=60, mip_gap=1e-6))
                if res.infeasible:
                    values.append(None)
                    continue
                assert res.proven_optimal, (inst.name, f, alg, res.status)
                assert check(inst, res.w, tol=1e-6)["feasible"], (inst.name, f, alg)
                values.append(res.objective)
        if values[0] is None:
            assert all(v is None for v in values), inst.name
        else:
            assert max(values) - min(values) <= 1e-5 * max(values), (inst.name, values)


def test_relaxations_are_lower_bounds_and_ordered():
    """Each relaxation bounds the optimum from below and tighter formulations give larger bounds."""
    for inst in _instances(seeds=(0, 1)):
        opt = solve_mip(inst, MIPConfig(mip_gap=1e-6))
        if not opt.feasible:
            continue
        bounds = [solve_relaxation(inst, f).bound for f in ("bigm", "split", "perspective")]
        assert bounds[0] <= bounds[1] + 1e-6 <= bounds[2] + 2e-6 <= opt.objective + 1e-4, (inst.name, bounds, opt.objective)


def test_qp_layer_matches_cplex_qp():
    """The ADMM constraint layer and CPLEX's QP give the same weights on the optimal support."""
    for inst in _instances(n=40):
        opt = solve_mip(inst, MIPConfig())
        if not opt.feasible:
            continue
        support = np.flatnonzero(opt.z > 0.5)
        ref = solve_support_qp(inst, support)
        mine = solve_supports(inst, [support])[0]
        assert mine.w is not None, inst.name
        assert abs(objective(inst, mine.w) - ref.objective) <= 1e-5 * ref.objective, inst.name
        assert check(inst, mine.w, tol=1e-5)["feasible"], inst.name


def test_projection_is_feasible_and_idempotent():
    rng = np.random.default_rng(1)
    for _ in range(20):
        n = 12
        lo, hi = np.full(n, 0.02), np.full(n, 0.3)
        x = project_box_simplex(rng.normal(0.1, 0.2, n), lo, hi)
        assert abs(x.sum() - 1) < 1e-9 and np.all(x >= lo - 1e-12) and np.all(x <= hi + 1e-12)
        assert np.allclose(project_box_simplex(x, lo, hi), x, atol=1e-9)


def test_predictor_never_reuses_a_prediction_for_another_instance():
    """Two instances with one name but different previous portfolios get their own
    predictions, and repeated calls on one instance are cached."""
    from dataclasses import replace

    from experiments.common import MODELS, Predictor

    if not (MODELS / "gnn.pt").exists():
        return
    a = generate(SynthSpec(n_assets=50, level="full"), seed=0)
    b = replace(a, w_prev=np.roll(a.w_prev, 7))
    assert a.name == b.name
    pred = Predictor("gnn")
    pa, pb, again = pred(a), pred(b), pred(b)
    assert np.array_equal(pb[0], Predictor("gnn")(b)[0]) and not np.array_equal(pa[0], pb[0])
    assert again[0] is pb[0]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
