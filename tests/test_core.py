"""Correctness checks of the numerical core. Run with

    python -m tests.test_core [cplex,scip]

Each check compares two independent computations of the same quantity. The
solver checks run for every MIP solver that is installed, or for those named
on the command line (or in $TEST_SOLVERS).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.synthetic import SynthSpec, generate, project_box_simplex  # noqa: E402
from mip.solver import (  # noqa: E402
    SOLVERS, MIPConfig, PortfolioModel, backend, get_solver, set_solver, solve_mip, solve_relaxation, solve_support_qp,
)  # fmt: skip
from mip.formulation import OBJ_SCALE, check, objective  # noqa: E402
from neural_network.qp_layer import solve_supports  # noqa: E402


def _solvers() -> list:
    """Installed MIP solvers, restricted to $TEST_SOLVERS (comma-separated) when set."""
    wanted = [s for s in os.environ.get("TEST_SOLVERS", ",".join(SOLVERS)).split(",") if s]
    out = []
    for name in wanted:
        try:
            backend(name)
            out.append(name)
        except ImportError:
            print(f"skip {name}: not installed")
    return out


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
    branch-and-cut, must reach the same optimal value (with every solver)."""
    for solver in _solvers():
        for inst in _instances():
            values = []
            for f in ("bigm", "split", "perspective"):
                for alg in ("bb", "bc"):
                    cfg = MIPConfig(formulation=f, algorithm=alg, time_limit=60, mip_gap=1e-6, solver=solver)
                    res = solve_mip(inst, cfg)
                    if res.infeasible:
                        values.append(None)
                        continue
                    assert res.proven_optimal, (solver, inst.name, f, alg, res.status)
                    assert check(inst, res.w, tol=1e-6)["feasible"], (solver, inst.name, f, alg)
                    values.append(res.objective)
            if values[0] is None:
                assert all(v is None for v in values), (solver, inst.name)
            else:
                assert max(values) - min(values) <= 1e-5 * max(values), (solver, inst.name, values)


def test_relaxations_are_lower_bounds_and_ordered():
    """Each relaxation bounds the optimum from below and tighter formulations give larger bounds."""
    for solver in _solvers():
        for inst in _instances(seeds=(0, 1)):
            opt = solve_mip(inst, MIPConfig(mip_gap=1e-6), solver=solver)
            if not opt.feasible:
                continue
            bounds = [solve_relaxation(inst, f, solver=solver).bound for f in ("bigm", "split", "perspective")]
            assert bounds[0] <= bounds[1] + 1e-6 <= bounds[2] + 2e-6 <= opt.objective + 1e-4, \
                (solver, inst.name, bounds, opt.objective)  # fmt: skip


def test_qp_layer_matches_solver_qp():
    """The ADMM constraint layer and the solver's QP give the same weights on the optimal support."""
    for solver in _solvers():
        for inst in _instances(n=40):
            opt = solve_mip(inst, MIPConfig(), solver=solver)
            if not opt.feasible:
                continue
            support = np.flatnonzero(opt.z > 0.5)
            ref = solve_support_qp(inst, support, solver=solver)
            mine = solve_supports(inst, [support])[0]
            assert mine.w is not None, (solver, inst.name)
            assert abs(objective(inst, mine.w) - ref.objective) <= 1e-5 * ref.objective, (solver, inst.name)
            assert check(inst, mine.w, tol=1e-5)["feasible"], (solver, inst.name)


def test_solvers_agree():
    """CPLEX and SCIP find the same optimum (SCIP proves at most a 1e-5 gap), the same
    support QP, and valid relaxation bounds (SCIP's is below CPLEX's barrier value and
    within 0.5% of it); the hooks of the hybrid methods (fixing, trust region, MIP
    start, flip row) work in both."""
    solvers = _solvers()
    if len(solvers) < 2:
        return
    for inst in list(_instances(n=40, seeds=(0,))) + [generate(SynthSpec(n_assets=60, level="full"), seed=4)]:
        mip = {s: solve_mip(inst, MIPConfig(mip_gap=1e-6), solver=s) for s in solvers}
        if not mip["cplex"].feasible:
            assert all(r.infeasible for r in mip.values()), inst.name
            continue
        best = mip["cplex"].objective
        for s, r in mip.items():
            assert r.proven_optimal and abs(r.objective - best) <= 2e-5 * best, (s, inst.name, r.objective, best)
            assert r.bound <= best * (1 + 1e-6), (s, inst.name, r.bound, best)
        rel = {s: solve_relaxation(inst, solver=s).bound for s in solvers}
        assert rel["cplex"] * (1 - 5e-3) <= rel["scip"] <= rel["cplex"] * (1 + 1e-6), (inst.name, rel)
        support = mip["cplex"].z > 0.5
        qp = {s: solve_support_qp(inst, support, solver=s).objective for s in solvers}
        assert max(qp.values()) - min(qp.values()) <= 1e-6 * best, (inst.name, qp)
        # hooks: fix half of the optimal support in and some names out, start from the optimum
        z = mip["cplex"].z
        ones, zeros = np.flatnonzero(z > 0.5)[::2], np.flatnonzero(z < 0.5)[::3]
        start = (mip["cplex"].w, z)
        for s in solvers:
            r = solve_mip(inst, MIPConfig(mip_gap=1e-6), fix_zero=zeros, fix_one=ones, start=start, solver=s)
            assert r.proven_optimal and abs(r.objective - best) <= 2e-5 * best, (s, inst.name, "fix")
            assert np.all(r.z[ones] == 1) and np.all(r.z[zeros] == 0), (s, inst.name, "fix")
            r = solve_mip(inst, MIPConfig(mip_gap=1e-6), trust_region=(zeros, ones, 0), solver=s)
            assert np.all(r.z[ones] == 1) and np.all(r.z[zeros] == 0), (s, inst.name, "trust region")
            m = PortfolioModel(inst, "perspective", relax=True, solver=s)
            m.add_flip_row(zeros, ones)
            r = m.solve(MIPConfig())
            assert r.infeasible or r.z[zeros].sum() + (1 - r.z[ones]).sum() >= 1 - 1e-6, (s, inst.name, "flip row")


def test_clarabel_relaxation_matches_cplex():
    """Clarabel's relaxations equal CPLEX's barrier ones: bounds to 1e-6 of the optimum, and z to
    1e-4 for split and perspective (big-M has many optimal z), with fixings, and infeasibility
    detected the same way."""
    try:
        import clarabel  # noqa: F401

        backend("cplex")
    except ImportError:
        print("skip clarabel: clarabel or cplex not installed")
        return
    for inst in list(_instances(n=40, seeds=(0, 1))) + [generate(SynthSpec(n_assets=60, level="full"), seed=4)]:
        opt = solve_mip(inst, MIPConfig(), solver="cplex")
        scale = opt.objective if opt.feasible else 1.0
        for f in ("bigm", "split", "perspective"):
            for fz, fo in (((), ()), (list(range(0, inst.n, 5)), [int(np.argmax(inst.b))])):
                a = solve_relaxation(inst, f, fz, fo, solver="cplex")
                b = solve_relaxation(inst, f, fz, fo, relax_solver="clarabel")
                if a.infeasible or b.infeasible:
                    assert not a.feasible and not b.feasible, (inst.name, f, a.status, b.status)
                    continue
                if not a.feasible:  # CPLEX's barrier gave up; nothing to compare
                    continue
                assert b.proven_optimal and abs(b.bound - a.bound) <= 1e-6 * scale, (inst.name, f, a.bound, b.bound)
                if f != "bigm":
                    assert np.abs(b.z - a.z).max() <= 1e-4, (inst.name, f, np.abs(b.z - a.z).max())


def test_solver_choice():
    """Argument > MIPConfig.solver > $MIP_SOLVER > cplex."""
    from mip.solver import _pick

    old = os.environ.pop("MIP_SOLVER", None)
    old_relax = os.environ.pop("RELAX_SOLVER", None)
    try:
        assert get_solver() == "cplex"
        set_solver("scip")
        assert get_solver() == "scip" and _pick(None, MIPConfig()) == "scip"
        assert _pick(None, MIPConfig(solver="cplex")) == "cplex"
        assert _pick("scip", MIPConfig(solver="cplex")) == "scip"
        assert MIPConfig(solver="cplex").label.startswith("cplex-") and MIPConfig().label.startswith("scip-")
        # relaxation solver: argument > MIPConfig.relax_solver > $RELAX_SOLVER > the MIP solver
        from mip.solver import get_relax_solver, set_relax_solver

        assert get_relax_solver() is None
        set_relax_solver("clarabel")
        assert get_relax_solver() == "clarabel" and get_relax_solver("none") is None
        set_relax_solver(None)
        assert get_relax_solver() is None
        try:
            get_solver("gurobi")
            raise AssertionError("unknown solver accepted")
        except ValueError:
            pass
    finally:
        os.environ.pop("MIP_SOLVER", None)
        os.environ.pop("RELAX_SOLVER", None)
        if old is not None:
            os.environ["MIP_SOLVER"] = old
        if old_relax is not None:
            os.environ["RELAX_SOLVER"] = old_relax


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

    from experiments.common import Predictor, model_path

    if not model_path("gnn").exists():
        return
    a = generate(SynthSpec(n_assets=50, level="full"), seed=0)
    b = replace(a, w_prev=np.roll(a.w_prev, 7))
    assert a.name == b.name
    pred = Predictor("gnn")
    pa, pb, again = pred(a), pred(b), pred(b)
    assert np.array_equal(pb[0], Predictor("gnn")(b)[0]) and not np.array_equal(pa[0], pb[0])
    assert again[0] is pb[0]


if __name__ == "__main__":
    if len(sys.argv) > 1:
        os.environ["TEST_SOLVERS"] = sys.argv[1]
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
