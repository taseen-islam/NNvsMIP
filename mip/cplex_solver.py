"""CPLEX models of the tracking problem in `formulation.py`.

The models are built from the solver-neutral description in `base.py`
(`build_spec`); `scip_solver.py` builds the same models in SCIP. Code outside
`mip/` should import from `mip.solver`, which picks the backend.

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

import cplex
import numpy as np

from .base import (  # noqa: F401  (re-exported for code that imports them from here)
    ALGORITHMS,
    FORMULATIONS,
    REFERENCE,
    CommunityEditionLimit,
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

INF = cplex.infinity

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


def _bound(v: float) -> float:
    return INF if v == np.inf else -INF if v == -np.inf else v


def _new_cplex() -> cplex.Cplex:
    c = cplex.Cplex()
    for stream in (c.set_results_stream, c.set_log_stream, c.set_warning_stream, c.set_error_stream):
        stream(None)
    c.objective.set_sense(c.objective.sense.minimize)
    return c


def _load_spec(c: cplex.Cplex, spec: ModelSpec) -> None:
    """Columns, objective and rows of `spec` into an empty minimisation model."""
    for blk in spec.blocks:
        args = dict(blk)
        for key in ("lb", "ub"):
            if key in args:
                args[key] = [_bound(v) for v in args[key]]
        c.variables.add(**args)
    c.objective.set_quadratic(spec.quad)
    c.objective.set_offset(spec.offset)
    c.linear_constraints.add(lin_expr=spec.rows, senses=spec.senses, rhs=spec.rhs, range_values=spec.rng)
    for x, s, z in spec.cones:  # x^2 - s z <= 0
        c.quadratic_constraints.add(quad_expr=[[x, s], [x, z], [1.0, -1.0]], sense="L", rhs=0.0)


class PortfolioModel(ModelBase):
    """A CPLEX model of one instance (column layout: see `base.build_spec`)."""

    solver = "cplex"

    def _load(self, spec: ModelSpec) -> None:
        self.cpx = _new_cplex()
        try:
            _load_spec(self.cpx, spec)
        except cplex.exceptions.CplexError as err:  # pragma: no cover
            raise SolverError(f"CPLEX rejected the model: {err}") from err

    def _set_bounds(self, lower: list, upper: list) -> None:
        if upper:
            self.cpx.variables.set_upper_bounds(upper)
        if lower:
            self.cpx.variables.set_lower_bounds(lower)

    def _add_row(self, cols: list, vals: list, sense: str, rhs: float) -> None:
        self.cpx.linear_constraints.add(lin_expr=[[cols, vals]], senses=sense, rhs=[rhs])

    def _add_start(self, x: list) -> None:
        cols = list(range(self.cpx.variables.get_num()))
        self.cpx.MIP_starts.add(cplex.SparsePair(ind=cols, val=x), self.cpx.MIP_starts.effort_level.auto)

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
            if config.node_limit is not None:
                p.mip.limits.nodes.set(config.node_limit)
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
            raise SolverError(f"{inst.name}: CPLEX error: {str(err).strip()}") from None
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
    idx = support_index(support)
    ns = len(idx)
    if ns == 0:
        return SolveResult(status="empty support", status_code=-1, infeasible=True)
    c = _new_cplex()
    _load_spec(c, build_support_spec(inst, idx))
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
