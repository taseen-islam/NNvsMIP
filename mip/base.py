"""Solver-neutral parts of the MIP layer, shared by the CPLEX and SCIP backends.

    MIPConfig, SolveResult, REFERENCE   how to solve, and what a solve returns
    get_solver                          which backend to use: an explicit name, else
                                        the MIP_SOLVER environment variable, else "cplex"
    build_spec, build_support_spec      the models of `cplex_solver.py`'s docstring as plain
                                        data (columns, objective, rows, cones), so that
                                        every backend solves exactly the same problem
    ModelBase                           column layout and the hooks the hybrid methods use
                                        (fixing, trust region, extra rows, MIP starts);
                                        a backend implements `_load`, `_set_bounds`,
                                        `_add_row`, `_add_start` and `solve`
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np

from .formulation import OBJ_SCALE, Instance

INF = float("inf")
FORMULATIONS = ("bigm", "split", "perspective")
ALGORITHMS = ("bc", "bb")
SOLVERS = ("cplex", "scip")
DEFAULT_SOLVER = "cplex"
SOLVER_ENV = "MIP_SOLVER"
RELAX_SOLVERS = ("clarabel",)  # optional solver for continuous relaxations (None = the MIP solver)
RELAX_SOLVER_ENV = "RELAX_SOLVER"


def get_relax_solver(name: str | None = None) -> str | None:
    """The relaxation solver: `name` if given, else $RELAX_SOLVER, else None (= the MIP solver).
    The name of a MIP solver ("cplex", "scip") also means None."""
    name = (name or os.environ.get(RELAX_SOLVER_ENV) or "").strip().lower()
    if name in ("", "none", *SOLVERS):
        return None
    if name not in RELAX_SOLVERS:
        raise ValueError(f"unknown relaxation solver {name!r}; choose one of {RELAX_SOLVERS} (or none).")
    return name


def get_solver(name: str | None = None) -> str:
    """The backend to use: `name` if given, else $MIP_SOLVER, else "cplex"."""
    name = (name or os.environ.get(SOLVER_ENV) or DEFAULT_SOLVER).strip().lower()
    if name not in SOLVERS:
        raise ValueError(f"unknown MIP solver {name!r}; choose one of {SOLVERS}.")
    return name


@dataclass(frozen=True)
class MIPConfig:
    """How to solve an instance.

    solver          "cplex" or "scip"; None = $MIP_SOLVER, else "cplex"
    formulation     "bigm", "split" or "perspective"
    algorithm       "bc" (branch-and-cut) or "bb" (plain branch-and-bound)
    time_limit      wall-clock seconds
    mip_gap         relative optimality gap at which the solver stops
    threads         1 everywhere in this project, so that run times of the solver,
                    the networks and the hybrids are comparable (SCIP always uses one)
    node_limit      stop after this many branch-and-bound nodes (None = no limit)
    miqcp_strategy  CPLEX, perspective only: 1 = QCP at each node, 2 = outer
                    approximation, 0 = let CPLEX choose. Ignored by SCIP.
    qcp_tol         CPLEX, perspective only: barrier convergence tolerance for QCPs.
                    Ignored by SCIP.
    emphasis        MIP emphasis (0 balanced, 1 feasibility, 2 optimality, 3 best bound, ...)
    numerical_emphasis  ask the solver for extra numerical care (used by the retry ladder)
    pool            return the distinct supports the solver found along the way
    trajectory      record (time, incumbent, bound) every time the incumbent improves
    relax_solver    "clarabel" solves continuous relaxations with Clarabel instead of the
                    MIP solver; None = $RELAX_SOLVER, else the MIP solver
    """

    formulation: str = "perspective"
    algorithm: str = "bc"
    time_limit: float = 60.0
    mip_gap: float = 1e-4
    threads: int = 1
    miqcp_strategy: int = 1
    qcp_tol: float = 1e-9
    emphasis: int = 0
    numerical_emphasis: bool = False
    seed: int | None = None
    pool: bool = False
    trajectory: bool = False
    solver: str | None = None
    node_limit: int | None = None
    relax_solver: str | None = None

    @property
    def label(self) -> str:
        return f"{get_solver(self.solver)}-{self.formulation}-{self.algorithm}"


REFERENCE = MIPConfig(formulation="perspective", algorithm="bc", time_limit=120.0, mip_gap=1e-6, pool=True)


@dataclass
class SolveResult:
    """Outcome of one solver call.

    objective   the project's own objective of `w` (not the solver's number);
                nan if there is no solution
    bound       best lower bound (MIP), or the optimal value of a relaxation
    gap         (objective - bound) / |objective|
    feasible    a solution was returned
    infeasible  the solver proved that none exists
    runtime     wall-clock seconds of model construction plus optimisation,
                summed over retries
    det_ticks   CPLEX deterministic time; nan for SCIP, which has no such measure
    retries     how many times the solve was repeated after CPLEX error 3019
                ("failure to solve MIP subproblem": the barrier could not solve
                a node QCP to the requested cone tolerance); for SCIP, 1 if the
                solve was repeated with numerics emphasis after a SCIP error
    """

    status: str
    status_code: int
    w: np.ndarray | None = None
    z: np.ndarray | None = None
    objective: float = float("nan")
    reported_objective: float = float("nan")
    bound: float = float("nan")
    gap: float = float("nan")
    nodes: int = 0
    runtime: float = 0.0
    solve_time: float = 0.0
    det_ticks: float = 0.0
    proven_optimal: bool = False
    feasible: bool = False
    infeasible: bool = False
    retries: int = 0
    pool: list = field(default_factory=list)
    trajectory: list = field(default_factory=list)


class SolverError(RuntimeError):
    """A MIP solver failed (raised by either backend)."""


class CommunityEditionLimit(SolverError):
    """The model exceeds the 1000-variable / 1000-constraint CPLEX Community Edition limit."""


def model_size(inst: Instance, formulation: str = "perspective") -> tuple[int, int]:
    """(variables, constraints) of the model for `inst`. The N cone
    constraints of the perspective model count toward the CPLEX Community Edition
    limit of 1000 constraints, which caps the universe at 300 names for
    level "factor" and about 190 for level "full". SCIP has no such limit."""
    n, k = inst.n, inst.k
    persp = formulation == "perspective"
    n_var = 2 * n + k + (n if persp else 0) + (n if inst.has_turnover else 0)
    n_row = k + 2 + 2 * n + inst.m + (2 * n + 1 if inst.has_turnover else 0) + (n if persp else 0)
    return n_var, n_row


# ---- the models as data ------------------------------------------------------ #
@dataclass
class ModelSpec:
    """A model as plain data, in the conventions of the CPLEX callable library.

    blocks  column blocks in order, each a dict with any of the keys obj, lb, ub,
            types (CPLEX defaults when absent: obj 0, lb 0, ub +inf; "B" columns
            have bounds [0, 1]); +-inf stands for an infinite bound
    quad    diagonal of Q in the objective  c'x + 1/2 x'Qx + offset
    rows    [indices, values] of each linear row, with senses (L, G, E, R),
            rhs and rng (a range row R means rhs <= a'x <= rhs + rng)
    cones   (x, s, z) column triples meaning  x^2 <= s z
    """

    blocks: list
    quad: list
    offset: float
    rows: list
    senses: str
    rhs: list
    rng: list
    cones: list = field(default_factory=list)

    @property
    def n_cols(self) -> int:
        return sum(len(next(iter(b.values()))) for b in self.blocks)


def build_spec(inst: Instance, formulation: str = "perspective", relax: bool = False) -> tuple[ModelSpec, dict]:
    """The model of one instance. Returns (spec, columns) with columns = dict of
    the index lists ix, iz, iy, is_, it.

    Column layout:  x (N) | z (N) | y (k) | s (N, perspective only) | t (N, turnover only)
    where x is w for "bigm" and the active weight a for "split" / "perspective".
    """
    if formulation not in FORMULATIONS:
        raise ValueError(f"formulation must be one of {FORMULATIONS}.")
    n, k = inst.n, inst.k
    b, d, R = inst.b, inst.d, inst.R
    ix = list(range(n))
    iz = list(range(n, 2 * n))
    iy = list(range(2 * n, 2 * n + k))
    nxt = 2 * n + k
    is_ = list(range(nxt, nxt + n)) if formulation == "perspective" else []
    nxt += len(is_)
    it = list(range(nxt, nxt + n)) if inst.has_turnover else []
    cols = dict(ix=ix, iz=iz, iy=iy, is_=is_, it=it)
    S = OBJ_SCALE

    # ---- columns ------------------------------------------------------
    blocks = []
    if formulation == "bigm":
        blocks.append(dict(obj=(-2 * S * d * b).tolist(), lb=[0.0] * n, ub=inst.upper.tolist()))
        z_obj = [0.0] * n
        x_quad = (2 * S * d).tolist()
    else:
        blocks.append(dict(lb=np.minimum(0.0, inst.lower - b).tolist(), ub=np.maximum(0.0, inst.upper - b).tolist()))
        z_obj = (-S * d * b * b).tolist()  # fixed charge: holding i saves d_i b_i^2
        x_quad = [0.0] * n if formulation == "perspective" else (2 * S * d).tolist()
    if relax:
        blocks.append(dict(obj=z_obj, lb=[0.0] * n, ub=[1.0] * n))
    else:
        blocks.append(dict(obj=z_obj, types="B" * n))
    blocks.append(dict(lb=[-INF] * k, ub=[INF] * k))
    quad = x_quad + [0.0] * n + [2 * S] * k
    if is_:
        amax = np.maximum(np.abs(inst.lower - b), np.abs(inst.upper - b))
        blocks.append(dict(obj=(S * d).tolist(), lb=[0.0] * n, ub=(amax**2).tolist()))
        quad += [0.0] * n
    if it:
        blocks.append(dict(lb=[0.0] * n, ub=[INF] * n))
        quad += [0.0] * n
    offset = float(S * np.sum(d * b * b))

    # ---- rows ---------------------------------------------------------
    rows, senses, rhs, rng = [], [], [], []

    def add(ind, val, sense, r, width=0.0):
        rows.append([ind, val])
        senses.append(sense)
        rhs.append(float(r))
        rng.append(float(width))

    def w_terms(coef, only=None):
        return _w_terms(inst, formulation, ix, iz, coef, only)

    # y_j = R_j'(w - b)
    for j in range(k):
        ind, val = w_terms(-R[:, j])
        add(ind + [iy[j]], val + [1.0], "E", -R[:, j] @ b)
    ind, val = w_terms(np.ones(n))
    add(ind, val, "E", 1.0)  # budget
    add(iz, [1.0] * n, "L", inst.K)  # cardinality
    lo_c = inst.lower if formulation == "bigm" else inst.lower - b
    up_c = inst.upper if formulation == "bigm" else inst.upper - b
    for i in range(n):  # min buy-in / max position, switched by z_i
        add([ix[i], iz[i]], [1.0, -float(up_c[i])], "L", 0.0)
        add([ix[i], iz[i]], [1.0, -float(lo_c[i])], "G", 0.0)
    for j in range(inst.m):  # factor / alpha / sector bands
        ind, val = w_terms(inst.A[j])
        lo, hi = inst.lo[j], inst.hi[j]
        if np.isfinite(lo) and np.isfinite(hi):
            add(ind, val, "R", lo, hi - lo)
        elif np.isfinite(lo):
            add(ind, val, "G", lo)
        elif np.isfinite(hi):
            add(ind, val, "L", hi)
    if it:  # t_i >= |w_i - w_prev_i|,  sum t <= 2 * max_turnover
        for i in range(n):
            e = np.zeros(n)
            e[i] = 1.0
            ind, val = w_terms(e, only=i)
            add(ind + [it[i]], [-v for v in val] + [1.0], "G", -inst.w_prev[i])
            add(ind + [it[i]], val + [1.0], "G", inst.w_prev[i])
        add(it, [1.0] * n, "L", 2.0 * inst.max_turnover)
    cones = [(ix[i], is_[i], iz[i]) for i in range(n)] if is_ else []  # a_i^2 <= s_i z_i
    spec = ModelSpec(blocks=blocks, quad=quad, offset=offset, rows=rows, senses="".join(senses),
                     rhs=rhs, rng=rng, cones=cones)  # fmt: skip
    return spec, cols


def build_support_spec(inst: Instance, idx: np.ndarray) -> ModelSpec:
    """Best weights when the names `idx` are held (a convex QP).

    Column layout:  w (|idx|) | y (k) | t (|idx|, turnover only)
    """
    ns, k = len(idx), inst.k
    b, d, R = inst.b, inst.d, inst.R
    S = OBJ_SCALE
    iw, iy = list(range(ns)), list(range(ns, ns + k))
    blocks = [dict(obj=(-2 * S * d[idx] * b[idx]).tolist(), lb=inst.lower[idx].tolist(), ub=inst.upper[idx].tolist()),
              dict(lb=[-INF] * k, ub=[INF] * k)]  # fmt: skip
    quad = (2 * S * d[idx]).tolist() + [2 * S] * k
    rows, senses, rhs, rng = [], [], [], []
    for j in range(k):
        rows.append([iw + [iy[j]], (-R[idx, j]).tolist() + [1.0]])
        senses.append("E"); rhs.append(float(-R[:, j] @ b)); rng.append(0.0)  # noqa: E702
    rows.append([iw, [1.0] * ns])
    senses.append("E"); rhs.append(1.0); rng.append(0.0)  # noqa: E702
    for j in range(inst.m):
        lo, hi = inst.lo[j], inst.hi[j]
        if not (np.isfinite(lo) or np.isfinite(hi)):
            continue
        rows.append([iw, inst.A[j, idx].tolist()])
        if np.isfinite(lo) and np.isfinite(hi):
            senses.append("R"); rhs.append(float(lo)); rng.append(float(hi - lo))  # noqa: E702
        elif np.isfinite(lo):
            senses.append("G"); rhs.append(float(lo)); rng.append(0.0)  # noqa: E702
        else:
            senses.append("L"); rhs.append(float(hi)); rng.append(0.0)  # noqa: E702
    if inst.has_turnover:
        it = list(range(ns + k, 2 * ns + k))
        blocks.append(dict(lb=[0.0] * ns, ub=[INF] * ns))
        quad += [0.0] * ns
        wp = inst.w_prev
        for q, i in enumerate(idx):
            rows.append([[iw[q], it[q]], [-1.0, 1.0]])
            senses.append("G"); rhs.append(float(-wp[i])); rng.append(0.0)  # noqa: E702
            rows.append([[iw[q], it[q]], [1.0, 1.0]])
            senses.append("G"); rhs.append(float(wp[i])); rng.append(0.0)  # noqa: E702
        sold = float(wp.sum() - wp[idx].sum())  # names dropped entirely
        rows.append([it, [1.0] * ns])
        senses.append("L"); rhs.append(2.0 * inst.max_turnover - sold); rng.append(0.0)  # noqa: E702
    return ModelSpec(blocks=blocks, quad=quad, offset=float(S * np.sum(d * b * b)), rows=rows,
                     senses="".join(senses), rhs=rhs, rng=rng)  # fmt: skip


def support_index(support) -> np.ndarray:
    """Index array of a support given as a boolean mask or an index list."""
    sup = np.asarray(support)
    return np.flatnonzero(sup) if sup.dtype == bool else np.unique(sup.astype(int))


def _w_terms(inst, formulation, ix, iz, coef, only=None) -> tuple[list, list]:
    """Columns and coefficients of  sum_i coef_i w_i  in this formulation."""
    idx = range(inst.n) if only is None else [only]
    if formulation == "bigm":
        return [ix[i] for i in idx], [float(coef[i]) for i in idx]
    b = inst.b
    return (
        [ix[i] for i in idx] + [iz[i] for i in idx],
        [float(coef[i]) for i in idx] + [float(coef[i] * b[i]) for i in idx],
    )


# ---- the model object ---------------------------------------------------------- #
class ModelBase:
    """A model of one instance in some backend (see `build_spec` for the column layout).

    Subclasses implement:
        _load(spec)                     build the solver model
        _set_bounds(lower, upper)       lists of (column, value)
        _add_row(cols, vals, sense, rhs)
        _add_start(x)                   full column vector of a starting solution
        solve(config) -> SolveResult
    """

    solver = ""

    def __init__(self, inst: Instance, formulation: str = "perspective", relax: bool = False):
        if formulation not in FORMULATIONS:
            raise ValueError(f"formulation must be one of {FORMULATIONS}.")
        t0 = time.perf_counter()
        self.inst, self.formulation, self.relaxed = inst, formulation, relax
        spec, cols = build_spec(inst, formulation, relax)
        self.spec = spec
        self.ix, self.iz, self.iy, self.is_, self.it = cols["ix"], cols["iz"], cols["iy"], cols["is_"], cols["it"]
        self._load(spec)
        self.build_time = time.perf_counter() - t0

    # ---- backend hooks --------------------------------------------------- #
    def _load(self, spec: ModelSpec) -> None:
        raise NotImplementedError

    def _set_bounds(self, lower: list, upper: list) -> None:
        raise NotImplementedError

    def _add_row(self, cols: list, vals: list, sense: str, rhs: float) -> None:
        raise NotImplementedError

    def _add_start(self, x: list) -> None:
        raise NotImplementedError

    def solve(self, config: MIPConfig = MIPConfig()) -> SolveResult:
        raise NotImplementedError

    # ---- helpers --------------------------------------------------------- #
    def _w_terms(self, coef: np.ndarray, only: int | None = None) -> tuple[list, list]:
        return _w_terms(self.inst, self.formulation, self.ix, self.iz, coef, only)

    def weights_from(self, x: np.ndarray, round_z: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """(w, z) from a full solution vector."""
        n = self.inst.n
        z = np.asarray(x[n : 2 * n], dtype=float)
        if round_z:
            z = np.round(z)
        w = np.asarray(x[:n], dtype=float) if self.formulation == "bigm" else x[:n] + self.inst.b * z
        if round_z:
            w = np.where(z > 0.5, w, 0.0)
        return w, z

    def full_vector(self, w: np.ndarray, z: np.ndarray) -> list:
        """Full column vector of a (w, z) pair, for MIP starts."""
        inst = self.inst
        x = w if self.formulation == "bigm" else w - inst.b * z
        parts = [x, z, inst.R.T @ (w - inst.b)]
        if self.is_:
            parts.append(x * x)
        if self.it:
            parts.append(np.abs(w - inst.w_prev))
        return np.concatenate(parts).tolist()

    # ---- hooks for the hybrid methods ------------------------------------ #
    def fix(self, zero=(), one=()) -> None:
        """Fix inclusion variables: z_i = 0 for `zero`, z_i = 1 for `one`."""
        zero, one = [int(i) for i in zero], [int(i) for i in one]
        self._set_bounds(lower=[(self.iz[i], 1.0) for i in one], upper=[(self.iz[i], 0.0) for i in zero])

    def add_trust_region(self, zero, one, delta: int) -> None:
        """Predict-and-search neighbourhood of Han et al. [2]:

            sum_{i in zero} z_i + sum_{i in one} (1 - z_i) <= delta,

        i.e. at most `delta` of the predicted inclusions may be overturned.
        """
        zero, one = [int(i) for i in zero], [int(i) for i in one]
        if not zero and not one:
            return
        self._add_row([self.iz[i] for i in zero] + [self.iz[i] for i in one],
                      [1.0] * len(zero) + [-1.0] * len(one), "L", float(delta - len(one)))  # fmt: skip

    def add_flip_row(self, zero, one) -> None:
        """At least one of the fixings is overturned:

            sum_{i in zero} z_i + sum_{i in one} (1 - z_i) >= 1.
        """
        zero, one = [int(i) for i in zero], [int(i) for i in one]
        self._add_row([self.iz[i] for i in zero] + [self.iz[i] for i in one],
                      [1.0] * len(zero) + [-1.0] * len(one), "G", 1.0 - len(one))  # fmt: skip

    def add_row(self, cols, vals, sense: str, rhs: float) -> None:
        """Add the linear row  vals' x[cols] (sense) rhs, sense one of "L", "G", "E"."""
        if sense not in ("L", "G", "E"):
            raise ValueError("sense must be 'L', 'G' or 'E'.")
        self._add_row([int(c) for c in cols], [float(v) for v in vals], sense, float(rhs))

    def add_start(self, w: np.ndarray, z: np.ndarray) -> None:
        """Give the solver a complete starting solution (a MIP start)."""
        self._add_start(self.full_vector(np.asarray(w, float), np.asarray(z, float)))
