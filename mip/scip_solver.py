"""SCIP models of the tracking problem in `formulation.py` (through PySCIPOpt).

The same three formulations as `cplex_solver.py`, built from the same
solver-neutral description (`base.build_spec`), with the same public functions
and results. Code outside `mip/` should import from `mip.solver`, which picks
the backend (`MIP_SOLVER=scip`, `--solver scip` or `MIPConfig(solver="scip")`).

How the CPLEX model maps to SCIP:

    quadratic objective  SCIP objectives are linear, so  1/2 x'Qx  (Q diagonal)
                         becomes an epigraph variable: with EPIGRAPH = "single"
                         (default) one eta >= 1/2 x'Qx, with "separable" one
                         r_j >= (Q_jj / 2) x_j^2 per squared term. Each epigraph
                         constraint may be violated by SCIP's feasibility
                         tolerance, so one epigraph keeps the objective error
                         small: separate ones made continuous relaxations at
                         100-300 names slower and less accurate (the split
                         relaxation at 300 names timed out), at the same MIP speed.
    cones                a_i^2 <= s_i z_i stays a quadratic constraint (CONE_FORM
                         "quadratic"); SCIP recognises it as a rotated cone. The
                         norm form sqrt((2x)^2 + (s - z)^2) <= s + z ("soc") gave
                         accurate points but useless bounds and hit every time limit.
    scaling              objective weights of nonlinear terms are moved into
                         their constraints (see `_Loaded`), so SCIP's feasibility
                         tolerance does not become a large objective error
    "bc"                 SCIP's default branch-and-cut
    "bb"                 general-purpose cutting planes, primal heuristics and
                         probing off; the nonlinear constraints' own cuts stay on,
                         because they are how SCIP solves each node's convex
                         relaxation (CPLEX's "bb" also solves every node QP)
    statuses             "optimal" and "gaplimit" (stopped at the requested gap,
                         CPLEX's "optimal within tolerance") count as proven
                         optimal; status_code is 1000 + the position in STATUSES

Continuous problems (relaxations, support QPs). SCIP is a branch-and-cut solver:
it bounds a convex problem with cutting planes and finds points with a local NLP
solver (Ipopt, bundled with PySCIPOpt). The points are accurate, but the cut bound
stalls 1e-5 to 1e-4 below the optimum, so with SCIP's default stopping gap of 0 a
relaxation would branch on continuous variables until the time limit. These solves
therefore stop at CONTINUOUS_GAP (1e-4, relative). For a relaxation `bound` is
SCIP's dual bound, a valid lower bound at most CONTINUOUS_GAP below SCIP's value;
a relaxation stopped by the time limit still returns that bound and its best
point, with proven_optimal False. SCIP's perspective relaxation is less exact than
CPLEX's barrier: on test instances its value was 0.03-0.14% below CPLEX's and its
z up to 3e-3 away (SCIP's points use the feasibility tolerance), so its bound is
valid but slightly weaker.

MIP gaps below 1e-5. The perspective model's cone constraints are only satisfied to
SCIP's feasibility tolerance, so SCIP cannot reliably prove a 1e-6 gap: on test
instances it branched for 300,000 nodes and then aborted with "unresolved numerical
troubles in LP", or ran into the time limit, where a 1e-5 gap took 0.3 s. Requested
gaps below SCIP_MIN_MIP_GAP (1e-5) are therefore raised to it; `gap` reports the gap
actually reached. (REFERENCE asks for 1e-6, so SCIP labels are proven to 1e-5.)

Errors. If SCIP aborts after it has found a solution (SoPlex occasionally reports
"error in LP solver"), the result keeps that solution and SCIP's dual bound, which
are valid, with status "error: ..." and proven_optimal False. If it aborts before
finding one, `solve_mip` and `solve_relaxation` rebuild the model and retry once
with SCIP's numerics emphasis; `retries` is then 1.

CPLEX-only settings (miqcp_strategy, qcp_tol), the CPLEX retry ladder and the
deterministic time (det_ticks, nan here) have no SCIP counterpart. SCIP runs on
one thread, so `threads` is ignored. `bound` is SCIP's dual bound, a valid lower
bound also for relaxations (the cascade certificates rely on that).
"""

from __future__ import annotations

import ctypes
import os
import sys
import time
import warnings
from contextlib import contextmanager

import numpy as np
from pyscipopt import SCIP_EVENTTYPE, SCIP_PARAMEMPHASIS, SCIP_PARAMSETTING, Eventhdlr, Model, quicksum, sqrt
from pyscipopt.scip import ExprCons

from .base import (  # noqa: F401  (re-exported)
    ALGORITHMS,
    FORMULATIONS,
    REFERENCE,
    MIPConfig,
    ModelBase,
    ModelSpec,
    SolveResult,
    SolverError,
    build_support_spec,
    model_size,
    support_index,
)
from .formulation import Instance, objective

EPIGRAPH = "single"  # or "separable"
CONE_FORM = "quadratic"  # or "soc"
CONTINUOUS_GAP = 1e-4  # relative stopping gap of relaxations and support QPs (see the module docstring)
SCIP_MIN_MIP_GAP = 1e-5  # smaller requested MIP gaps are raised to this (see the module docstring)
SUPPORT_QP_TIME_LIMIT = 60.0  # seconds
# SoPlex, SCIP's LP solver, prints some warnings (e.g. "Cannot set feasibility tolerance
# to small value ... without GMP") straight to the process's stdout/stderr, past
# hideOutput(). With SILENCE_NATIVE_OUTPUT the C-level output is discarded while SCIP solves.
SILENCE_NATIVE_OUTPUT = True
STATUSES = ("unknown", "optimal", "gaplimit", "infeasible", "unbounded", "inforunbd", "timelimit", "nodelimit",
            "totalnodelimit", "stallnodelimit", "memlimit", "sollimit", "bestsollimit", "restartlimit",
            "primallimit", "duallimit", "userinterrupt", "terminate")  # fmt: skip
_OPTIMAL = ("optimal", "gaplimit")
_INFEASIBLE = ("infeasible", "inforunbd")
# CPLEX MIP emphasis -> SCIP emphasis: 0 balanced, 1 feasibility, 2 optimality,
# 3 best bound, 4 hidden feasible solutions, 5 heuristic.
_EMPHASIS = {
    1: SCIP_PARAMEMPHASIS.FEASIBILITY,
    2: SCIP_PARAMEMPHASIS.OPTIMALITY,
    3: SCIP_PARAMEMPHASIS.PHASEPROOF,
    4: SCIP_PARAMEMPHASIS.PHASEFEAS,
    5: SCIP_PARAMEMPHASIS.FEASIBILITY,
}


@contextmanager
def _native_output_silenced():
    """Discard what native code writes to file descriptors 1 and 2 inside the block."""
    if not SILENCE_NATIVE_OUTPUT:
        yield
        return
    libc = ctypes.CDLL(None)
    sys.stdout.flush()
    sys.stderr.flush()
    saved = (os.dup(1), os.dup(2))
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        yield
    finally:
        libc.fflush(None)  # native buffers still pointing at /dev/null
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        for fd in (*saved, devnull):
            os.close(fd)


def _optimize(m: Model, name: str) -> str | None:
    """Optimize. If SCIP aborts after finding a solution, return the error message
    (the best solution and the dual bound can still be read and are valid); if it
    aborts without one, raise SolverError."""
    try:
        with _native_output_silenced():
            m.optimize()
    except Exception as err:  # noqa: BLE001
        msg = str(err).strip()
        try:
            has_solution = m.getNSols() > 0
        except Exception:  # noqa: BLE001
            has_solution = False
        if not has_solution:
            raise SolverError(f"{name}: SCIP error: {msg}") from None
        return msg
    return None


def _status(m: Model, error: str | None = None) -> tuple[str, int]:
    """(status, status_code); an aborted solve gets "error: <message>" and code 999."""
    if error is not None:
        return f"error: {error}", 999
    return _status_of(m)


def _status_of(m: Model) -> tuple[str, int]:
    s = m.getStatus()
    return s, 1000 + (STATUSES.index(s) if s in STATUSES else 0)


def _finite(m: Model, v: float) -> float:
    return float(np.inf) if v >= m.infinity() else float(-np.inf) if v <= -m.infinity() else float(v)


def _new_model() -> Model:
    m = Model()
    m.hideOutput()
    return m


class _Loaded:
    """A `ModelSpec` loaded into a SCIP model.

    Scaling. SCIP accepts a solution whose constraints are violated by up to its
    feasibility tolerance (about 1e-6). A violation in a column with a large
    objective coefficient becomes a large objective error: the factor terms
    cost OBJ_SCALE = 1e4 per unit, the perspective columns s_i cost
    OBJ_SCALE d_i. So every objective weight of a nonlinear term is moved into
    its constraint and the column itself costs 1:

        epigraph   r_j >= c_j x_j^2            (c_j = Q_jj / 2), cost 1
        cones      s_i' = c_i s_i,  c_i x_i^2 <= s_i' z_i,  cost 1

    `scale` holds these column factors (SCIP column = scale * spec column);
    `values` and `start` convert back and forth.

    cols   the model's columns in spec order
    epi    epigraph variables and, for each, the (column, coefficient) terms it
           bounds:  e >= sum_j coef_j x_j^2
    """

    def __init__(self, m: Model, spec: ModelSpec):
        self.m = m
        obj, lb, ub, binary = [], [], [], []
        for blk in spec.blocks:
            n = len(next(iter(blk.values())))
            b = "types" in blk
            obj += list(blk.get("obj", [0.0] * n))
            lb += list(blk.get("lb", [0.0] * n))
            ub += list(blk.get("ub", [1.0 if b else np.inf] * n))
            binary += [b] * n
        scale = np.ones(len(obj))
        for _, s, _ in spec.cones:
            if obj[s] > 0 and spec.quad[s] == 0:
                scale[s] = obj[s]
        self.scale = scale
        self.cols = [
            m.addVar(vtype="B" if binary[j] else "C", obj=float(obj[j] / scale[j]),
                     lb=None if lb[j] == -np.inf else float(lb[j] * scale[j]),
                     ub=None if ub[j] == np.inf else float(ub[j] * scale[j]))
            for j in range(len(obj))
        ]  # fmt: skip
        cols = self.cols
        terms = [(j, 0.5 * q) for j, q in enumerate(spec.quad) if q != 0.0]
        self.epi = []
        groups = [terms] if EPIGRAPH == "single" and terms else [[t] for t in terms]
        for group in groups:
            e = m.addVar(lb=0.0, ub=None, obj=1.0)
            m.addCons(quicksum(c * cols[j] * cols[j] for j, c in group) - e <= 0.0)
            self.epi.append((e, group))
        if spec.offset:
            m.addObjoffset(spec.offset)
        for (ind, val), sense, r, width in zip(spec.rows, spec.senses, spec.rhs, spec.rng):
            self.add_row(ind, val, sense, r, width)
        for x, s, z in spec.cones:  # x^2 <= s z  ->  c x^2 <= s' z  with c = scale_s
            c = float(scale[s])
            if CONE_FORM == "soc":  # the same rotated cone as a norm: sqrt((2 sqrt(c) x)^2 + (s' - z)^2) <= s' + z
                m.addCons(sqrt(4.0 * c * cols[x] * cols[x] + (cols[s] - cols[z]) * (cols[s] - cols[z]))
                          - cols[s] - cols[z] <= 0.0)  # fmt: skip
            else:
                m.addCons(c * cols[x] * cols[x] - cols[s] * cols[z] <= 0.0)

    def add_row(self, ind, val, sense, rhs, width=0.0):
        expr = quicksum(float(v / self.scale[i]) * self.cols[i] for i, v in zip(ind, val))
        lhs, rhs_ = {"L": (None, rhs), "G": (rhs, None), "E": (rhs, rhs), "R": (rhs, rhs + width)}[sense]
        self.m.addCons(ExprCons(expr, lhs=lhs, rhs=rhs_))

    def set_bound(self, j: int, value: float, upper: bool) -> None:
        (self.m.chgVarUb if upper else self.m.chgVarLb)(self.cols[j], float(value * self.scale[j]))

    def values(self, sol=None) -> np.ndarray:
        """Solution in spec columns (the best solution by default)."""
        m = self.m
        sol = m.getBestSol() if sol is None else sol
        return np.array([m.getSolVal(sol, v) for v in self.cols]) / self.scale

    def start(self, x) -> None:
        m = self.m
        sol = m.createSol()
        for v, val, sc in zip(self.cols, x, self.scale):
            m.setSolVal(sol, v, float(val * sc))
        for e, terms in self.epi:
            m.setSolVal(sol, e, float(sum(c * x[j] * x[j] for j, c in terms)))
        m.addSol(sol, free=True)


class PortfolioModel(ModelBase):
    """A SCIP model of one instance (column layout: see `base.build_spec`)."""

    solver = "scip"

    def _load(self, spec: ModelSpec) -> None:
        self.scip = _new_model()
        try:
            self._m = _Loaded(self.scip, spec)
        except Exception as err:  # pragma: no cover
            raise SolverError(f"SCIP rejected the model: {err}") from err

    def _set_bounds(self, lower: list, upper: list) -> None:
        for j, v in upper:
            self._m.set_bound(j, v, upper=True)
        for j, v in lower:
            self._m.set_bound(j, v, upper=False)

    def _add_row(self, cols: list, vals: list, sense: str, rhs: float) -> None:
        self._m.add_row(cols, vals, sense, rhs)

    def _add_start(self, x: list) -> None:
        self._m.start(x)

    # ---- solve ----------------------------------------------------------- #
    def solve(self, config: MIPConfig = MIPConfig()) -> SolveResult:
        m, inst = self.scip, self.inst
        if config.algorithm not in ALGORITHMS:
            raise ValueError(f"algorithm must be one of {ALGORITHMS}.")
        m.setParam("limits/time", float(config.time_limit))
        if config.seed is not None:
            m.setParam("randomization/randomseedshift", int(config.seed))
        if not self.relaxed:
            if config.emphasis in _EMPHASIS:
                m.setEmphasis(_EMPHASIS[config.emphasis], quiet=True)
            elif config.emphasis:
                warnings.warn(f"SCIP has no counterpart of CPLEX MIP emphasis {config.emphasis}; using defaults.")
            if config.algorithm == "bb":
                _plain_branch_and_bound(m)
            m.setParam("limits/gap", max(float(config.mip_gap), SCIP_MIN_MIP_GAP))
            m.setParam("limits/absgap", 1e-9)
            if config.node_limit is not None:
                m.setParam("limits/nodes", int(config.node_limit))
        else:
            m.setParam("limits/gap", CONTINUOUS_GAP)
        if config.numerical_emphasis:
            m.setEmphasis(SCIP_PARAMEMPHASIS.NUMERICS, quiet=True)
        trace = None
        if config.trajectory and not self.relaxed:
            trace = _Trace(self)
            m.includeEventhdlr(trace, "trace", "records each improving incumbent")

        t0 = time.perf_counter()
        if trace is not None:
            trace.t0 = t0
        error = _optimize(m, inst.name)
        solve_time = time.perf_counter() - t0

        status, code = _status(m, error)
        res = SolveResult(status=status, status_code=code, solve_time=solve_time,
                          runtime=self.build_time + solve_time, det_ticks=float("nan"))  # fmt: skip
        if trace is not None:
            res.trajectory = trace.log
        res.proven_optimal = status in _OPTIMAL
        res.infeasible = status in _INFEASIBLE
        bound = _finite(m, m.getDualbound())
        if self.relaxed:
            # The dual bound is valid whenever it exists, also after a time limit.
            res.bound = bound if not res.infeasible else float("nan")
            if m.getNSols() > 0 and not res.infeasible:
                res.w, res.z = self.weights_from(self._m.values(), round_z=False)
                res.reported_objective = m.getObjVal()
                res.objective = objective(inst, res.w)
                res.feasible = np.isfinite(res.bound)
            return res

        res.nodes = int(m.getNNodes())
        res.bound = bound
        if m.getNSols() > 0:
            res.w, res.z = self.weights_from(self._m.values())
            res.reported_objective = m.getObjVal()
            res.objective = objective(inst, res.w)
            res.feasible = True
            if np.isfinite(res.bound):
                res.gap = max(0.0, (res.objective - res.bound) / max(abs(res.objective), 1e-12))
            if config.pool:
                res.pool = self._pool()
        return res

    def _pool(self) -> list:
        """Distinct supports among SCIP's stored solutions as (objective, z), best first."""
        m, seen, out = self.scip, set(), []
        for sol in m.getSols():
            z = np.round([m.getSolVal(sol, self._m.cols[j]) for j in self.iz]).astype(np.int8)
            key = z.tobytes()
            if key not in seen:
                seen.add(key)
                out.append((float(m.getSolObjVal(sol)), z))
        return sorted(out, key=lambda t: t[0])


class _Trace(Eventhdlr):
    """Records (seconds, incumbent objective, best bound, nodes) at each new incumbent."""

    def __init__(self, model: PortfolioModel):
        self.portfolio, self.log, self.best, self.t0 = model, [], float("inf"), time.perf_counter()

    def eventinit(self):
        self.model.catchEvent(SCIP_EVENTTYPE.BESTSOLFOUND, self)

    def eventexit(self):
        self.model.dropEvent(SCIP_EVENTTYPE.BESTSOLFOUND, self)

    def eventexec(self, event):
        m = self.model
        sol = m.getBestSol()
        inc = m.getSolObjVal(sol)
        if inc < self.best - 1e-9 * max(1.0, abs(inc)):
            self.best = inc
            w, _ = self.portfolio.weights_from(self.portfolio._m.values(sol))
            self.log.append((time.perf_counter() - self.t0, objective(self.portfolio.inst, w),
                             _finite(m, m.getDualbound()), int(m.getNNodes())))  # fmt: skip


def _plain_branch_and_bound(m: Model) -> None:
    """Switch off everything that makes SCIP more than branch-and-bound.

    As in CPLEX's "bb", each node's convex relaxation is still solved: in SCIP that
    takes the nonlinear constraint handler's outer-approximation cuts, so only the
    general-purpose cutting planes (separators such as Gomory and MIR, and the
    cuts of the other constraint handlers, e.g. knapsack covers) are switched off.
    """
    for name in m.getParams():
        if name.startswith("separating/") and name.endswith("/freq"):
            m.setParam(name, -1)  # no general-purpose cutting planes
        elif name.startswith("constraints/") and name.endswith("/sepafreq") and not name.startswith("constraints/nonlinear/"):
            m.setParam(name, -1)
    m.setHeuristics(SCIP_PARAMSETTING.OFF)  # no primal heuristics
    m.setParam("propagating/probing/maxprerounds", 0)  # no probing
    m.setParam("propagating/probing/freq", -1)


# ---- convenience wrappers ------------------------------------------------- #
def _with_retry(attempt, config: MIPConfig) -> SolveResult:
    """Run `attempt(config)`; if SCIP fails (e.g. "error in LP solver"), rebuild and
    retry once with SCIP's numerics emphasis, the counterpart of CPLEX's retry ladder.
    The runtime of both attempts is counted."""
    from dataclasses import replace

    t0 = time.perf_counter()
    try:
        return attempt(config)
    except SolverError:
        if config.numerical_emphasis:
            raise
        res = attempt(replace(config, numerical_emphasis=True))
        res.runtime, res.retries = time.perf_counter() - t0, 1
        return res


def solve_mip(
    inst: Instance,
    config: MIPConfig = MIPConfig(),
    fix_zero=(),
    fix_one=(),
    trust_region: tuple | None = None,
    start: tuple | None = None,
) -> SolveResult:
    """Solve an instance with SCIP (arguments as in `cplex_solver.solve_mip`)."""

    def attempt(cfg: MIPConfig) -> SolveResult:
        model = PortfolioModel(inst, cfg.formulation)
        model.fix(fix_zero, fix_one)
        if trust_region is not None:
            model.add_trust_region(*trust_region)
        if start is not None:
            model.add_start(*start)
        return model.solve(cfg)

    return _with_retry(attempt, config)


def solve_relaxation(inst: Instance, formulation: str = "perspective", fix_zero=(), fix_one=(),
                     config: MIPConfig = MIPConfig()) -> SolveResult:  # fmt: skip
    """Continuous relaxation (z in [0, 1]). `bound` is SCIP's dual bound, a valid
    lower bound on the optimal value; `z` and `w` are the fractional solution."""

    def attempt(cfg: MIPConfig) -> SolveResult:
        model = PortfolioModel(inst, formulation, relax=True)
        model.fix(fix_zero, fix_one)
        return model.solve(cfg)

    return _with_retry(attempt, config)


def solve_support_qp(inst: Instance, support, threads: int = 1) -> SolveResult:
    """Best weights when the set of names held is fixed (a convex QP).

    `support` is a boolean mask or an index list. Every name in it is held, so
    its weight lies in [lower_i, upper_i]; every other name has weight 0.
    `threads` is accepted for compatibility; SCIP uses one.
    """
    t0 = time.perf_counter()
    idx = support_index(support)
    ns = len(idx)
    if ns == 0:
        return SolveResult(status="empty support", status_code=-1, infeasible=True)
    m = _new_model()
    loaded = _Loaded(m, build_support_spec(inst, idx))
    m.setParam("limits/gap", CONTINUOUS_GAP)
    m.setParam("limits/time", SUPPORT_QP_TIME_LIMIT)
    t1 = time.perf_counter()
    error = _optimize(m, inst.name)
    status, code = _status(m, error)
    res = SolveResult(
        status=status, status_code=code, solve_time=time.perf_counter() - t1, runtime=time.perf_counter() - t0,
        proven_optimal=status in _OPTIMAL, infeasible=status in _INFEASIBLE, det_ticks=float("nan"),
    )  # fmt: skip
    if m.getNSols() > 0 and not res.infeasible:
        w = np.zeros(inst.n)
        w[idx] = loaded.values()[:ns]
        z = np.zeros(inst.n)
        z[idx] = 1.0
        res.w, res.z, res.feasible = w, z, True
        res.reported_objective = m.getObjVal()
        res.objective = objective(inst, w)
        res.bound = _finite(m, m.getDualbound())
        res.gap = max(0.0, (res.objective - res.bound) / max(abs(res.objective), 1e-12)) if np.isfinite(res.bound) else np.nan
    return res
