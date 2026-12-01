"""CPLEX models of the tracking problem in `formulation.py`.

Three formulations of the same problem (identical integer-feasible sets and
optimal values, very different continuous relaxations):

    "bigm"         Variables w, z. The textbook model: l z <= w <= u z.
                   Its relaxation can hold every name at benchmark weight with
                   z_i = w_i / u_i, so the root bound is almost zero.

    "split"        Variables a, z with  w_i = b_i z_i + a_i  (a_i = active
                   weight of a held name). Because z_i is binary,
                       d_i (w_i - b_i)^2 = d_i a_i^2 + d_i b_i^2 (1 - z_i),
                   so the cost of excluding a name becomes a linear fixed
                   charge. Still a MIQP with linear constraints.

    "perspective"  "split" plus the perspective of the remaining quadratic:
                   d_i a_i^2 is replaced by d_i s_i with the rotated cone
                   a_i^2 <= s_i z_i. This is the convex hull of each separable
                   term and gives a mixed-integer second-order cone program.

All three use the factor structure: with  B Sigma_f B' = R R'  the factor
variance is sum_j y_j^2 where  y = R'(w - b), so the Hessian is diagonal.

Two search algorithms:
    "bc"  CPLEX branch-and-cut with its default cuts, heuristics and dynamic search
    "bb"  plain branch-and-bound: no cutting planes, no primal heuristics, no
          probing, traditional tree search

Numerical note. For the perspective model CPLEX's default node strategy (outer
approximation, `miqcpstrat` 2) with the default cone tolerance returned
"integer optimal" solutions that were up to 1.5% worse than the true optimum
on our instances. Solving a QCP relaxation at every node (`miqcpstrat` 1) with
`qcpconvergetol` 1e-9 did not, so that is the default here.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cplex
import numpy as np

from .formulation import OBJ_SCALE, Instance, objective

INF = cplex.infinity
FORMULATIONS = ("bigm", "split", "perspective")
ALGORITHMS = ("bc", "bb")

# CPLEX status codes used below.
_MIP_OPTIMAL = (101, 102)  # optimal, optimal within tolerance
_MIP_INFEASIBLE = (103, 119)  # infeasible, infeasible-or-unbounded
_CONT_OPTIMAL = (1,)
_CONT_INFEASIBLE = (2, 3, 4)  # unbounded, infeasible, infeasible-or-unbounded
NUMERICAL_FAILURE = 3019  # CPLEX error "Failure to solve MIP subproblem"
# Settings tried in turn after a numerical failure of the perspective model.
RETRY_LADDER = (
    dict(qcp_tol=1e-8, numerical_emphasis=True),
    dict(qcp_tol=1e-7, numerical_emphasis=True),
    dict(qcp_tol=1e-9, miqcp_strategy=2, numerical_emphasis=True),
)


@dataclass(frozen=True)
class MIPConfig:
    """How to solve an instance with CPLEX.

    formulation     "bigm", "split" or "perspective"
    algorithm       "bc" (branch-and-cut) or "bb" (plain branch-and-bound)
    time_limit      wall-clock seconds
    mip_gap         relative optimality gap at which CPLEX stops
    threads         1 everywhere in this project, so that run times of CPLEX,
                    the networks and the hybrids are comparable
    miqcp_strategy  perspective only: 1 = QCP at each node, 2 = outer
                    approximation, 0 = let CPLEX choose
    qcp_tol         perspective only: barrier convergence tolerance for QCPs
    emphasis        CPLEX MIP emphasis (0 balanced, 1 feasibility, 2 optimality, ...)
    numerical_emphasis  ask CPLEX for extra numerical care (used by the retry ladder)
    pool            return the distinct supports CPLEX found along the way
    trajectory      record (time, incumbent, bound) every time the incumbent improves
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

    @property
    def label(self) -> str:
        return f"cplex-{self.formulation}-{self.algorithm}"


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
    retries     how many times the solve was repeated after CPLEX error 3019
                ("failure to solve MIP subproblem": the barrier could not solve
                a node QCP to the requested cone tolerance)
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


class CommunityEditionLimit(RuntimeError):
    """The model exceeds the 1000-variable / 1000-constraint Community Edition limit."""


def model_size(inst: Instance, formulation: str = "perspective") -> tuple[int, int]:
    """(variables, constraints) of the CPLEX model for `inst`. The N cone
    constraints of the perspective model count toward the Community Edition
    limit of 1000 constraints, which caps the universe at 300 names for
    level "factor" and about 190 for level "full"."""
    n, k = inst.n, inst.k
    persp = formulation == "perspective"
    n_var = 2 * n + k + (n if persp else 0) + (n if inst.has_turnover else 0)
    n_row = k + 2 + 2 * n + inst.m + (2 * n + 1 if inst.has_turnover else 0) + (n if persp else 0)
    return n_var, n_row


class PortfolioModel:
    """A CPLEX model of one instance.

    Column layout:  x (N) | z (N) | y (k) | s (N, perspective only) | t (N, turnover only)
    where x is w for "bigm" and the active weight a for "split" / "perspective".
    """

    def __init__(self, inst: Instance, formulation: str = "perspective", relax: bool = False):
        if formulation not in FORMULATIONS:
            raise ValueError(f"formulation must be one of {FORMULATIONS}.")
        t0 = time.perf_counter()
        self.inst, self.formulation, self.relaxed = inst, formulation, relax
        n, k = inst.n, inst.k
        b, d, R = inst.b, inst.d, inst.R
        self.ix = list(range(n))
        self.iz = list(range(n, 2 * n))
        self.iy = list(range(2 * n, 2 * n + k))
        nxt = 2 * n + k
        self.is_ = list(range(nxt, nxt + n)) if formulation == "perspective" else []
        nxt += len(self.is_)
        self.it = list(range(nxt, nxt + n)) if inst.has_turnover else []

        c = cplex.Cplex()
        for stream in (c.set_results_stream, c.set_log_stream, c.set_warning_stream, c.set_error_stream):
            stream(None)
        self.cpx = c
        c.objective.set_sense(c.objective.sense.minimize)
        S = OBJ_SCALE

        # ---- columns ------------------------------------------------------
        if formulation == "bigm":
            c.variables.add(obj=(-2 * S * d * b).tolist(), lb=[0.0] * n, ub=inst.upper.tolist())
            z_obj = [0.0] * n
            x_quad = (2 * S * d).tolist()
        else:
            c.variables.add(
                lb=np.minimum(0.0, inst.lower - b).tolist(), ub=np.maximum(0.0, inst.upper - b).tolist()
            )
            z_obj = (-S * d * b * b).tolist()  # fixed charge: holding i saves d_i b_i^2
            x_quad = [0.0] * n if formulation == "perspective" else (2 * S * d).tolist()
        if relax:
            c.variables.add(obj=z_obj, lb=[0.0] * n, ub=[1.0] * n)
        else:
            c.variables.add(obj=z_obj, types="B" * n)
        c.variables.add(lb=[-INF] * k, ub=[INF] * k)
        quad = x_quad + [0.0] * n + [2 * S] * k
        if self.is_:
            amax = np.maximum(np.abs(inst.lower - b), np.abs(inst.upper - b))
            c.variables.add(obj=(S * d).tolist(), lb=[0.0] * n, ub=(amax**2).tolist())
            quad += [0.0] * n
        if self.it:
            c.variables.add(lb=[0.0] * n, ub=[INF] * n)
            quad += [0.0] * n
        c.objective.set_quadratic(quad)
        c.objective.set_offset(float(S * np.sum(d * b * b)))

        # ---- rows ---------------------------------------------------------
        rows, senses, rhs, rng = [], [], [], []

        def add(ind, val, sense, r, width=0.0):
            rows.append([ind, val])
            senses.append(sense)
            rhs.append(float(r))
            rng.append(float(width))

        # y_j = R_j'(w - b)
        for j in range(k):
            ind, val = self._w_terms(-R[:, j])
            add(ind + [self.iy[j]], val + [1.0], "E", -R[:, j] @ b)
        ind, val = self._w_terms(np.ones(n))
        add(ind, val, "E", 1.0)  # budget
        add(self.iz, [1.0] * n, "L", inst.K)  # cardinality
        lo_c = inst.lower if formulation == "bigm" else inst.lower - b
        up_c = inst.upper if formulation == "bigm" else inst.upper - b
        for i in range(n):  # min buy-in / max position, switched by z_i
            add([self.ix[i], self.iz[i]], [1.0, -float(up_c[i])], "L", 0.0)
            add([self.ix[i], self.iz[i]], [1.0, -float(lo_c[i])], "G", 0.0)
        for j in range(inst.m):  # factor / alpha / sector bands
            ind, val = self._w_terms(inst.A[j])
            lo, hi = inst.lo[j], inst.hi[j]
            if np.isfinite(lo) and np.isfinite(hi):
                add(ind, val, "R", lo, hi - lo)
            elif np.isfinite(lo):
                add(ind, val, "G", lo)
            elif np.isfinite(hi):
                add(ind, val, "L", hi)
        if self.it:  # t_i >= |w_i - w_prev_i|,  sum t <= 2 * max_turnover
            for i in range(n):
                e = np.zeros(n)
                e[i] = 1.0
                ind, val = self._w_terms(e, only=i)
                add(ind + [self.it[i]], [-v for v in val] + [1.0], "G", -inst.w_prev[i])
                add(ind + [self.it[i]], val + [1.0], "G", inst.w_prev[i])
            add(self.it, [1.0] * n, "L", 2.0 * inst.max_turnover)
        try:
            c.linear_constraints.add(lin_expr=rows, senses="".join(senses), rhs=rhs, range_values=rng)
            for i in range(n) if self.is_ else ():  # a_i^2 <= s_i z_i
                c.quadratic_constraints.add(
                    quad_expr=[[self.ix[i], self.is_[i]], [self.ix[i], self.iz[i]], [1.0, -1.0]],
                    sense="L", rhs=0.0,
                )  # fmt: skip
        except cplex.exceptions.CplexError as err:  # pragma: no cover
            raise RuntimeError(f"CPLEX rejected the model: {err}") from err
        self.build_time = time.perf_counter() - t0

    # ---- helpers --------------------------------------------------------- #
    def _w_terms(self, coef: np.ndarray, only: int | None = None) -> tuple[list, list]:
        """Columns and coefficients of  sum_i coef_i w_i  in this formulation."""
        idx = range(self.inst.n) if only is None else [only]
        if self.formulation == "bigm":
            return [self.ix[i] for i in idx], [float(coef[i]) for i in idx]
        b = self.inst.b
        return (
            [self.ix[i] for i in idx] + [self.iz[i] for i in idx],
            [float(coef[i]) for i in idx] + [float(coef[i] * b[i]) for i in idx],
        )

    def weights_from(self, x: np.ndarray, round_z: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """(w, z) from a full CPLEX solution vector."""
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
        if zero:
            self.cpx.variables.set_upper_bounds([(self.iz[i], 0.0) for i in zero])
        if one:
            self.cpx.variables.set_lower_bounds([(self.iz[i], 1.0) for i in one])

    def add_trust_region(self, zero, one, delta: int) -> None:
        """Predict-and-search neighbourhood of Han et al. [2]:

            sum_{i in zero} z_i + sum_{i in one} (1 - z_i) <= delta,

        i.e. at most `delta` of the predicted inclusions may be overturned.
        """
        zero, one = [int(i) for i in zero], [int(i) for i in one]
        if not zero and not one:
            return
        self.cpx.linear_constraints.add(
            lin_expr=[[[self.iz[i] for i in zero] + [self.iz[i] for i in one], [1.0] * len(zero) + [-1.0] * len(one)]],
            senses="L",
            rhs=[float(delta - len(one))],
        )

    def add_start(self, w: np.ndarray, z: np.ndarray) -> None:
        """Give CPLEX a complete starting solution (a MIP start)."""
        cols = list(range(self.cpx.variables.get_num()))
        self.cpx.MIP_starts.add(
            cplex.SparsePair(ind=cols, val=self.full_vector(np.asarray(w, float), np.asarray(z, float))),
            self.cpx.MIP_starts.effort_level.auto,
        )

    # ---- solve ----------------------------------------------------------- #
    def solve(self, config: MIPConfig = MIPConfig()) -> SolveResult:
        c, inst = self.cpx, self.inst
        p = c.parameters
        p.threads.set(config.threads)
        p.timelimit.set(config.time_limit)
        if config.seed is not None:
            p.randomseed.set(config.seed)
        if self.formulation == "perspective":
            p.barrier.qcpconvergetol.set(config.qcp_tol)
        if config.numerical_emphasis:
            p.emphasis.numerical.set(1)
        if not self.relaxed:
            p.mip.tolerances.mipgap.set(config.mip_gap)
            p.mip.tolerances.absmipgap.set(1e-9)
            p.emphasis.mip.set(config.emphasis)
            if self.formulation == "perspective":
                p.mip.strategy.miqcpstrat.set(config.miqcp_strategy)
            if config.algorithm == "bb":
                _plain_branch_and_bound(p)
            elif config.algorithm != "bc":
                raise ValueError(f"algorithm must be one of {ALGORITHMS}.")
        trace = None
        if config.trajectory and not self.relaxed:
            trace = c.register_callback(_Trace)
            trace.model, trace.log, trace.best, trace.t0 = self, [], float("inf"), time.perf_counter()

        t0, d0 = time.perf_counter(), c.get_dettime()
        try:
            c.solve()
        except cplex.exceptions.CplexSolverError as err:
            if "1016" in str(err):
                n_var, n_row = model_size(inst, self.formulation)
                raise CommunityEditionLimit(
                    f"{inst.name}: {n_var} variables / {n_row} constraints exceed the CPLEX "
                    "Community Edition limit of 1000 each."
                ) from None
            if "3019" in str(err):  # a node QCP failed numerically; the caller may retry
                return SolveResult(
                    status="numerical failure (CPLEX 3019)", status_code=NUMERICAL_FAILURE,
                    solve_time=time.perf_counter() - t0, runtime=self.build_time + time.perf_counter() - t0,
                    det_ticks=c.get_dettime() - d0,
                )
            raise RuntimeError(f"{inst.name}: CPLEX error: {str(err).strip()}") from None
        solve_time, ticks = time.perf_counter() - t0, c.get_dettime() - d0

        sol = c.solution
        code = sol.get_status()
        res = SolveResult(
            status=sol.get_status_string(), status_code=code, solve_time=solve_time,
            runtime=self.build_time + solve_time, det_ticks=ticks,
        )  # fmt: skip
        if trace is not None:
            res.trajectory = trace.log
        if self.relaxed:
            res.proven_optimal = code in _CONT_OPTIMAL
            res.infeasible = code in _CONT_INFEASIBLE
            if res.proven_optimal:
                x = np.array(sol.get_values())
                res.w, res.z = self.weights_from(x, round_z=False)
                res.reported_objective = res.bound = sol.get_objective_value()
                res.objective = objective(inst, res.w)
                res.feasible = True
            return res

        res.proven_optimal = code in _MIP_OPTIMAL
        res.infeasible = code in _MIP_INFEASIBLE
        res.nodes = int(sol.progress.get_num_nodes_processed())
        try:
            res.bound = float(sol.MIP.get_best_objective())
        except cplex.exceptions.CplexError:
            pass
        if sol.is_primal_feasible():
            x = np.array(sol.get_values())
            res.w, res.z = self.weights_from(x)
            res.reported_objective = sol.get_objective_value()
            res.objective = objective(inst, res.w)
            res.feasible = True
            if np.isfinite(res.bound):
                res.gap = max(0.0, (res.objective - res.bound) / max(abs(res.objective), 1e-12))
            if config.pool:
                res.pool = self._pool()
        return res

    def _pool(self) -> list:
        """Distinct supports in CPLEX's solution pool as (objective, z), best first."""
        pool, seen, out = self.cpx.solution.pool, set(), []
        for s in range(pool.get_num()):
            z = np.round(pool.get_values(s, self.iz[0], self.iz[-1])).astype(np.int8)
            key = z.tobytes()
            if key not in seen:
                seen.add(key)
                out.append((float(pool.get_objective_value(s)), z))
        return sorted(out, key=lambda t: t[0])


class _Trace(cplex.callbacks.MIPInfoCallback):
    """Records (seconds, incumbent objective, best bound, nodes) at each new incumbent."""

    def __call__(self):
        if not self.has_incumbent():
            return
        inc = self.get_incumbent_objective_value()
        if inc < self.best - 1e-9 * max(1.0, abs(inc)):
            self.best = inc
            w, _ = self.model.weights_from(np.array(self.get_incumbent_values()))
            self.log.append(
                (time.perf_counter() - self.t0, objective(self.model.inst, w),
                 float(self.get_best_objective_value()), int(self.get_num_nodes()))
            )  # fmt: skip


def _plain_branch_and_bound(p) -> None:
    """Switch off everything that makes CPLEX more than branch-and-bound."""
    p.mip.strategy.search.set(1)  # traditional tree search (no dynamic search)
    p.mip.limits.cutpasses.set(-1)  # no cutting planes
    p.mip.strategy.heuristicfreq.set(-1)  # no node heuristics
    p.mip.strategy.rinsheur.set(-1)
    p.mip.strategy.fpheur.set(-1)
    p.mip.strategy.lbheur.set(0)
    p.mip.strategy.probe.set(-1)
    for name in ("heuristiceffort",):  # newer CPLEX versions only
        if hasattr(p.mip.strategy, name):
            getattr(p.mip.strategy, name).set(0.0)


# ---- convenience wrappers ------------------------------------------------- #
def solve_mip(
    inst: Instance,
    config: MIPConfig = MIPConfig(),
    fix_zero=(),
    fix_one=(),
    trust_region: tuple | None = None,
    start: tuple | None = None,
) -> SolveResult:
    """Solve an instance with CPLEX.

    fix_zero, fix_one  inclusion variables fixed in advance (neural diving)
    trust_region       (zero_idx, one_idx, delta) predict-and-search neighbourhood
    start              (w, z) passed as a MIP start
    """
    from dataclasses import replace

    def attempt(cfg: MIPConfig) -> SolveResult:
        model = PortfolioModel(inst, cfg.formulation)
        model.fix(fix_zero, fix_one)
        if trust_region is not None:
            model.add_trust_region(*trust_region)
        if start is not None:
            model.add_start(*start)
        return model.solve(cfg)

    res = attempt(config)
    spent, retries = res.runtime, 0
    for step in RETRY_LADDER if config.formulation == "perspective" else ():
        if res.status_code != NUMERICAL_FAILURE:
            break
        retries += 1
        left = max(1.0, config.time_limit - spent)
        res = attempt(replace(config, time_limit=left, **step))
        spent += res.runtime
    res.runtime, res.retries = spent, retries
    return res


def solve_relaxation(inst: Instance, formulation: str = "perspective", fix_zero=(), fix_one=(),
                     config: MIPConfig = MIPConfig()) -> SolveResult:  # fmt: skip
    """Continuous relaxation (z in [0, 1]). `bound` is a valid lower bound on
    the optimal value; `z` and `w` are the fractional solution.

    At the 1e-9 cone tolerance the barrier occasionally stops with "non-optimal"
    (numerical difficulties, about 2% of the Nasdaq-100 instances). The solve is
    then repeated with the looser settings of the retry ladder.
    """
    from dataclasses import replace

    def attempt(cfg: MIPConfig) -> SolveResult:
        model = PortfolioModel(inst, formulation, relax=True)
        model.fix(fix_zero, fix_one)
        return model.solve(cfg)

    res = attempt(config)
    spent, retries = res.runtime, 0
    for step in RETRY_LADDER[:2] if formulation == "perspective" else ():
        if res.proven_optimal or res.infeasible:
            break
        retries += 1
        res = attempt(replace(config, **step))
        spent += res.runtime
    res.runtime, res.retries = spent, retries
    return res


def solve_support_qp(inst: Instance, support, threads: int = 1) -> SolveResult:
    """Best weights when the set of names held is fixed (a convex QP).

    `support` is a boolean mask or an index list. Every name in it is held, so
    its weight lies in [lower_i, upper_i]; every other name has weight 0.
    """
    t0 = time.perf_counter()
    sup = np.asarray(support)
    idx = np.flatnonzero(sup) if sup.dtype == bool else np.unique(sup.astype(int))
    ns, k = len(idx), inst.k
    if ns == 0:
        return SolveResult(status="empty support", status_code=-1, infeasible=True)
    b, d, R = inst.b, inst.d, inst.R
    S = OBJ_SCALE
    c = cplex.Cplex()
    for stream in (c.set_results_stream, c.set_log_stream, c.set_warning_stream, c.set_error_stream):
        stream(None)
    c.objective.set_sense(c.objective.sense.minimize)
    iw, iy = list(range(ns)), list(range(ns, ns + k))
    c.variables.add(obj=(-2 * S * d[idx] * b[idx]).tolist(), lb=inst.lower[idx].tolist(), ub=inst.upper[idx].tolist())
    c.variables.add(lb=[-INF] * k, ub=[INF] * k)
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
        c.variables.add(lb=[0.0] * ns, ub=[INF] * ns)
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
    c.objective.set_quadratic(quad)
    c.objective.set_offset(float(S * np.sum(d * b * b)))
    c.linear_constraints.add(lin_expr=rows, senses="".join(senses), rhs=rhs, range_values=rng)
    c.parameters.threads.set(threads)
    c.parameters.barrier.convergetol.set(1e-10)
    t1 = time.perf_counter()
    c.solve()
    code = c.solution.get_status()
    res = SolveResult(
        status=c.solution.get_status_string(), status_code=code,
        solve_time=time.perf_counter() - t1, runtime=time.perf_counter() - t0,
        proven_optimal=code in _CONT_OPTIMAL, infeasible=code in _CONT_INFEASIBLE,
    )  # fmt: skip
    if res.proven_optimal:
        w = np.zeros(inst.n)
        w[idx] = c.solution.get_values(0, ns - 1)
        z = np.zeros(inst.n)
        z[idx] = 1.0
        res.w, res.z, res.feasible = w, z, True
        res.reported_objective = c.solution.get_objective_value()
        res.objective = res.bound = objective(inst, w)
        res.gap = 0.0
    return res
