"""Continuous relaxations with Clarabel, an interior-point conic solver (Apache 2.0).

The relaxation of a model (z in [0, 1]) is a convex QP (big-M, split) or a
second-order cone program (perspective). CPLEX solves it with its barrier;
SCIP, a branch-and-cut solver, bounds it with cutting planes, which took 50x
longer and stops short of the optimum (see `scip_solver.py`). Clarabel is a
barrier method like CPLEX's, free, and needs no licence, so it can stand in for
the relaxation step of either MIP solver:

    solve_relaxation(inst, relax_solver="clarabel")        # mip.solver
    MIPConfig(relax_solver="clarabel")
    RELAX_SOLVER=clarabel python -m ...  /  --relax-solver clarabel

It solves exactly the model of `base.build_spec(inst, formulation, relax=True)`:

    minimize    1/2 x'Px + q'x + offset         P = diag(quad)
    subject to  rows (E: zero cone; L, G, R: nonnegative cone), column bounds
                (nonnegative cone), and every rotated cone  a^2 <= s z  of the
                perspective model as the second-order cone
                ||(2a, s - z)|| <= s + z.

`bound` is Clarabel's dual objective (plus the offset): by weak duality a valid
lower bound up to the solver's tolerances (1e-8 relative gap, 1e-8 feasibility).
Only `solve_relaxation` uses Clarabel; MIP solves, support QPs and
`flipped_region_bound` stay with the MIP solver.
"""

from __future__ import annotations

import time

import numpy as np

from .base import MIPConfig, SolveResult, SolverError, build_spec
from .formulation import Instance, objective

# Clarabel statuses, and the code given to each (2000 + position).
STATUSES = ("Unsolved", "Solved", "PrimalInfeasible", "DualInfeasible", "AlmostSolved", "AlmostPrimalInfeasible",
            "AlmostDualInfeasible", "MaxIterations", "MaxTime", "NumericalError", "InsufficientProgress")  # fmt: skip


def _columns(spec) -> tuple:
    """Flat (obj, lb, ub) of every column, with CPLEX defaults for absent keys."""
    obj, lb, ub = [], [], []
    for blk in spec.blocks:
        n = len(next(iter(blk.values())))
        binary = "types" in blk
        obj += list(blk.get("obj", [0.0] * n))
        lb += list(blk.get("lb", [0.0] * n))
        ub += list(blk.get("ub", [1.0 if binary else np.inf] * n))
    return np.array(obj, float), np.array(lb, float), np.array(ub, float)


def solve_relaxation(inst: Instance, formulation: str = "perspective", fix_zero=(), fix_one=(),
                     config: MIPConfig = MIPConfig()) -> SolveResult:  # fmt: skip
    """Continuous relaxation (z in [0, 1]) solved by Clarabel. `bound` is the dual
    objective, a valid lower bound; `z` and `w` are the fractional solution."""
    import clarabel
    from scipy import sparse

    t0 = time.perf_counter()
    spec, cols = build_spec(inst, formulation, relax=True)
    q, lb, ub = _columns(spec)
    n = len(q)
    iz = cols["iz"]
    for i in fix_zero:
        ub[iz[int(i)]] = 0.0
    for i in fix_one:
        lb[iz[int(i)]] = 1.0

    # Constraint rows  A x + s = b,  s in cone. Zero cone (equalities) first, then the
    # nonnegative cone (inequalities and bounds), then one 3-dim SOC per perspective cone.
    eq_r, eq_c, eq_v, eq_b = [], [], [], []
    in_r, in_c, in_v, in_b = [], [], [], []

    def add(kind, ind, val, rhs):
        rows, c, v, b = (eq_r, eq_c, eq_v, eq_b) if kind == "eq" else (in_r, in_c, in_v, in_b)
        k = len(b)
        rows += [k] * len(ind)
        c += list(ind)
        v += list(val)
        b.append(float(rhs))

    for (ind, val), sense, r, w in zip(spec.rows, spec.senses, spec.rhs, spec.rng):
        if sense == "E":
            add("eq", ind, val, r)
        elif sense == "L":
            add("in", ind, val, r)  # a'x <= r
        elif sense == "G":
            add("in", ind, [-v for v in val], -r)  # -a'x <= -r
        else:  # R: r <= a'x <= r + w
            add("in", ind, [-v for v in val], -r)
            add("in", ind, val, r + w)
    for j in range(n):
        if np.isfinite(ub[j]):
            add("in", [j], [1.0], ub[j])
        if np.isfinite(lb[j]):
            add("in", [j], [-1.0], -lb[j])
    soc_r, soc_c, soc_v = [], [], []
    for k, (x, s, z) in enumerate(spec.cones):  # (s + z, 2x, s - z) in SOC:  -A x = that, b = 0
        base = 3 * k
        soc_r += [base, base, base + 1, base + 2, base + 2]
        soc_c += [s, z, x, s, z]
        soc_v += [-1.0, -1.0, -2.0, -1.0, 1.0]

    m_eq, m_in, m_soc = len(eq_b), len(in_b), 3 * len(spec.cones)
    rows = np.concatenate([np.array(eq_r, int), m_eq + np.array(in_r, int), m_eq + m_in + np.array(soc_r, int)])
    vals = np.concatenate([eq_v, in_v, soc_v]).astype(float)
    cidx = np.concatenate([eq_c, in_c, soc_c]).astype(int)
    A = sparse.csc_matrix((vals, (rows, cidx)), shape=(m_eq + m_in + m_soc, n))
    b = np.concatenate([eq_b, in_b, np.zeros(m_soc)])
    P = sparse.csc_matrix(sparse.diags(np.asarray(spec.quad, float)))  # diagonal = its own upper triangle
    cones = [clarabel.ZeroConeT(m_eq), clarabel.NonnegativeConeT(m_in)]
    cones += [clarabel.SecondOrderConeT(3) for _ in spec.cones]

    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_threads = max(1, int(config.threads))
    settings.time_limit = float(config.time_limit)
    try:
        solver = clarabel.DefaultSolver(P, q, A, b, cones, settings)
        t1 = time.perf_counter()
        sol = solver.solve()
    except Exception as err:  # noqa: BLE001
        raise SolverError(f"{inst.name}: Clarabel error: {err}") from None
    solve_time = time.perf_counter() - t1

    status = str(sol.status).split(".")[-1]
    code = 2000 + (STATUSES.index(status) if status in STATUSES else 0)
    res = SolveResult(status=f"clarabel: {status}", status_code=code, solve_time=solve_time,
                      runtime=time.perf_counter() - t0, det_ticks=float("nan"))  # fmt: skip
    res.proven_optimal = status == "Solved"
    res.infeasible = status == "PrimalInfeasible"
    if status in ("Solved", "AlmostSolved"):
        x = np.asarray(sol.x, float)
        n_z = inst.n
        z = x[n_z : 2 * n_z]
        w = x[:n_z] if formulation == "bigm" else x[:n_z] + inst.b * z
        res.w, res.z = w, z
        res.reported_objective = float(sol.obj_val) + spec.offset
        res.bound = min(float(sol.obj_val_dual), float(sol.obj_val)) + spec.offset
        res.objective = objective(inst, w)
        res.feasible = True
    return res
