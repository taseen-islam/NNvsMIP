"""Methods that combine inclusion predictions with a MIP solver (CPLEX or SCIP).

Every function takes an instance and the predicted inclusion probabilities `p`
(from any model) and returns a `stats.metrics.Outcome`. `runtime` covers the
solver work only; the caller adds network inference time.

Every function also takes `solver` ("cplex" or "scip"). The backend is, first
match wins: that argument, `config.solver`, the MIP_SOLVER environment
variable, "cplex" (see `mip.solver`).

Non-learned baselines (no network):
    bench_topk     hold the K largest benchmark names, solve the weight QP
    relax_round    solve the continuous relaxation, hold the K names with the
                   largest relaxed z, solve the weight QP

Learned:
    predict_qp        hold the K most probable names, solve the weight QP
                      (every binary fixed: the Delta = 0, full-coverage limit)
    fix_and_solve     fix the most confident share `coverage` of the binaries
                      and let the solver finish the remaining sub-MIP (Nair et al. [1])
    predict_and_search  keep all binaries free but allow at most `delta` of the
                      k0 predicted zeros and k1 predicted ones to be overturned
                      (Han et al. [2], Algorithm 1)
    warm_start        give the solver the predict_qp portfolio as a MIP start and
                      solve the full problem
    learned_dive      fix binaries in rounds, re-solving the relaxation after
                      each round; variables whose prediction disagrees with the
                      relaxation go first (Paulus & Krause [3])
    cascade           accept the network's portfolio when its gap to the
                      relaxation bound is small, otherwise repair it with a
                      warm-started trust-region solve
    cascade_fix       the same with a fix-and-solve repair; with verify=True
                      every returned portfolio is certified within the
                      threshold, using either the relaxation bound or the
                      flipped-region certificate (`flipped_region_bound`)
"""

from __future__ import annotations

import time

import numpy as np

from mip.solver import MIPConfig, PortfolioModel, solve_mip, solve_relaxation, solve_support_qp
from mip.formulation import Instance, objective
from stats.metrics import Outcome

SUBMIP = MIPConfig(formulation="perspective", algorithm="bc", time_limit=60.0, mip_gap=1e-4)


def _top(score: np.ndarray, k: int) -> np.ndarray:
    return np.sort(np.argsort(-score, kind="stable")[:k])


def _from_qp(res, t0: float, **info) -> Outcome:
    return Outcome(w=res.w if res.feasible else None, runtime=time.perf_counter() - t0, status=res.status, info=info)


def _from_mip(res, t0: float, **info) -> Outcome:
    return Outcome(
        w=res.w if res.feasible else None, runtime=time.perf_counter() - t0, status=res.status, nodes=res.nodes,
        info={"proven_optimal": res.proven_optimal, "infeasible": res.infeasible, "bound": res.bound,
              "retries": res.retries, **info},
    )  # fmt: skip


# ---- non-learned baselines ------------------------------------------------ #
def _backend(solver: str | None, config: MIPConfig | None = None) -> str | None:
    """The solver named by the argument, else by the config (None = $MIP_SOLVER / default)."""
    return solver or (config.solver if config is not None else None)


def bench_topk(inst: Instance, solver: str | None = None) -> Outcome:
    t0 = time.perf_counter()
    return _from_qp(solve_support_qp(inst, _top(inst.b, inst.K), solver=solver), t0)


def relax_round(inst: Instance, solver: str | None = None) -> Outcome:
    t0 = time.perf_counter()
    rel = solve_relaxation(inst, solver=solver)
    if not rel.feasible:
        return Outcome(w=None, runtime=time.perf_counter() - t0, status=rel.status)
    res = solve_support_qp(inst, _top(rel.z + 1e-6 * rel.w, inst.K), solver=solver)
    return _from_qp(res, t0, bound=rel.bound)


# ---- learned -------------------------------------------------------------- #
def predict_qp(inst: Instance, p: np.ndarray, solver: str | None = None) -> Outcome:
    t0 = time.perf_counter()
    return _from_qp(solve_support_qp(inst, _top(p, inst.K), solver=solver), t0)


def confident_fixings(p: np.ndarray, K: int, coverage: float) -> tuple:
    """The `coverage` share of binaries the network is surest about, split into
    (fix to 0, fix to 1). At most K names are fixed to 1."""
    n = len(p)
    order = np.argsort(-np.abs(p - 0.5), kind="stable")[: int(round(coverage * n))]
    ones = order[p[order] > 0.5]
    ones = ones[np.argsort(-p[ones], kind="stable")][:K]
    zeros = order[p[order] <= 0.5]
    return zeros, ones


def fix_and_solve(inst: Instance, p: np.ndarray, coverage: float = 0.7, config: MIPConfig = SUBMIP,
                  solver: str | None = None) -> Outcome:  # fmt: skip
    t0 = time.perf_counter()
    zeros, ones = confident_fixings(p, inst.K, coverage)
    res = solve_mip(inst, config, fix_zero=zeros, fix_one=ones, solver=solver)
    return _from_mip(res, t0, fixed=len(zeros) + len(ones))


def search_sets(p: np.ndarray, K: int, r0: float, r1: float) -> tuple:
    """Predict-and-search sets: the r0 share of the N - K least probable names
    (predicted 0) and the r1 share of the K most probable names (predicted 1)."""
    n = len(p)
    order = np.argsort(p, kind="stable")
    return order[: int(r0 * (n - K))], order[::-1][: int(r1 * K)]


def predict_and_search(inst: Instance, p: np.ndarray, r0: float = 0.9, r1: float = 0.5, delta: int = 2,
                       config: MIPConfig = SUBMIP, start: tuple | None = None,
                       solver: str | None = None) -> Outcome:  # fmt: skip
    t0 = time.perf_counter()
    zeros, ones = search_sets(p, inst.K, r0, r1)
    res = solve_mip(inst, config, trust_region=(zeros, ones, delta), start=start, solver=solver)
    return _from_mip(res, t0, k0=len(zeros), k1=len(ones), delta=delta)


def warm_start(inst: Instance, p: np.ndarray, config: MIPConfig = SUBMIP, solver: str | None = None) -> Outcome:
    t0 = time.perf_counter()
    solver = _backend(solver, config)
    qp = solve_support_qp(inst, _top(p, inst.K), solver=solver)
    res = solve_mip(inst, config, start=(qp.w, qp.z) if qp.feasible else None, solver=solver)
    return _from_mip(res, t0, start_feasible=qp.feasible, start_objective=qp.objective)


def learned_dive(inst: Instance, p: np.ndarray, rounds: int = 5, solver: str | None = None) -> Outcome:
    """Offline dive on the perspective relaxation.

    Each round fixes a batch of binaries to their predicted values and
    re-solves the relaxation. Following the idea of Paulus & Krause, variables
    whose predicted value differs from the current relaxed value are fixed
    first (fixing a variable the relaxation already agrees with changes
    nothing); ties go to the more confident prediction. A round that makes the
    relaxation infeasible is undone and its variables are left free. The dive
    stops when the relaxed z is integral, then the weight QP is solved.
    """
    t0 = time.perf_counter()
    n, K = inst.n, inst.K
    pred = np.zeros(n, dtype=bool)
    pred[_top(p, K)] = True
    conf = np.abs(p - 0.5)
    free = np.ones(n, dtype=bool)  # not yet fixed and still allowed to be fixed
    zeros, ones, solves = [], [], 0
    batch = int(np.ceil(n / rounds))
    rel = solve_relaxation(inst, solver=solver)
    solves += 1
    if not rel.feasible:
        return Outcome(w=None, runtime=time.perf_counter() - t0, status=rel.status, info={"relaxations": solves})
    z = rel.z
    while free.any() and np.any(np.minimum(z, 1 - z) > 1e-5):
        cand = np.flatnonzero(free)
        disagree = np.abs(pred[cand].astype(float) - z[cand])
        pick = cand[np.lexsort((-conf[cand], -disagree))][:batch]
        new0, new1 = pick[~pred[pick]].tolist(), pick[pred[pick]].tolist()
        trial = solve_relaxation(inst, fix_zero=zeros + new0, fix_one=ones + new1, solver=solver)
        solves += 1
        free[pick] = False
        if trial.feasible:
            zeros, ones, z = zeros + new0, ones + new1, trial.z
    res = solve_support_qp(inst, _top(z + 1e-6 * p, K), solver=solver)
    return _from_qp(res, t0, relaxations=solves)


def cascade(inst: Instance, p: np.ndarray, candidate: np.ndarray | None, threshold: float = 0.02,
            r0: float = 0.9, r1: float = 0.5, delta: int = 3, config: MIPConfig = SUBMIP,
            solver: str | None = None) -> Outcome:  # fmt: skip
    """Accept-or-repair pipeline.

    `candidate` is a feasible portfolio from the solver-free path (network +
    QP layer), or None. One relaxation solve gives a lower bound L; if
    (objective - L) / objective <= threshold the candidate is returned with
    that certified gap. Otherwise the solver searches the trust region around the
    prediction, warm started from the candidate.
    """
    t0 = time.perf_counter()
    solver = _backend(solver, config)
    rel = solve_relaxation(inst, solver=solver)
    bound = rel.bound if rel.feasible else np.nan
    if candidate is not None and np.isfinite(bound):
        obj = objective(inst, candidate)
        est = (obj - bound) / obj
        if est <= threshold:
            return Outcome(w=candidate, runtime=time.perf_counter() - t0, status="accepted",
                           info={"path": "accept", "certified_gap": est, "bound": bound})  # fmt: skip
    start = (candidate, (candidate > 1e-7).astype(float)) if candidate is not None else None
    out = predict_and_search(inst, p, r0, r1, delta, config, start=start, solver=solver)
    out.runtime = time.perf_counter() - t0
    out.info |= {"path": "repair", "bound": max(bound, out.info.get("bound", -np.inf)) if np.isfinite(bound) else out.info.get("bound")}
    if out.w is None and candidate is not None:  # trust region infeasible: keep the candidate
        out.w, out.status = candidate, "repair infeasible, candidate kept"
    return out


def flipped_region_bound(inst: Instance, zeros, ones, solver: str | None = None) -> float:
    """Lower bound on every portfolio that overturns at least one fixing.

    Continuous relaxation of the perspective model with the extra row
        sum_{i fixed to 0} z_i + sum_{i fixed to 1} (1 - z_i) >= 1.
    Returns +inf when that region is empty and -inf when the solve fails
    (so a failure can never certify anything).
    """
    model = PortfolioModel(inst, "perspective", relax=True, solver=solver)
    model.add_flip_row(zeros, ones)
    res = model.solve(MIPConfig())
    if res.proven_optimal:
        return res.bound
    return np.inf if res.infeasible else -np.inf


def cascade_fix(inst: Instance, p: np.ndarray, candidate: np.ndarray | None, threshold: float = 0.02,
                coverage: float = 0.7, config: MIPConfig = SUBMIP, verify: bool = False,
                certificate: str = "relax", relaxation=None, solver: str | None = None) -> Outcome:  # fmt: skip
    """Accept-or-repair pipeline whose repair step is fix-and-solve.

    relaxation: a result of `solve_relaxation(inst)` already computed (for
    example by a network that reads the relaxation); it is reused instead of
    solved again, and its time is then not counted here.

    1. One relaxation solve gives a lower bound L. If the solver-free
       `candidate` (network + QP layer) has (objective - L) / objective <=
       threshold it is returned with that certified gap  ("accept").
    2. Otherwise the `coverage` share of most confident binaries is fixed and
       the solver finishes the rest, starting from the candidate when there is one ("fix").
    3. If that sub-problem is infeasible or returns nothing, the full problem
       is solved, again starting from the candidate ("fallback"), so a feasible
       portfolio is returned whenever one exists.

    With verify=True the repaired portfolio is checked against a lower bound:
    if it is still more than `threshold` above it, the full problem is solved,
    starting from the repaired portfolio ("verified fallback"). Every portfolio
    returned is then within `threshold` of the optimum or proven optimal.

    certificate (used only with verify=True) chooses that bound:
        "relax"    the relaxation bound L of step 1
        "flipped"  the solver has proven the repair optimal (to its gap) inside the
                   region where the fixings hold, with bound L_in. Any better
                   portfolio overturns at least one fixing, and
                   `flipped_region_bound` bounds that region by L_out. So
                   max(L, min(L_in, L_out)) is a valid global bound. It costs
                   one more relaxation solve, made only when L alone fails.
    """
    if certificate not in ("relax", "flipped"):
        raise ValueError("certificate must be 'relax' or 'flipped'.")
    t0 = time.perf_counter()
    solver = _backend(solver, config)
    rel = solve_relaxation(inst, solver=solver) if relaxation is None else relaxation
    bound = rel.bound if rel.feasible else np.nan
    start = (candidate, (candidate > 1e-7).astype(float)) if candidate is not None else None
    if candidate is not None and np.isfinite(bound):
        obj = objective(inst, candidate)
        if (obj - bound) / obj <= threshold:
            return Outcome(w=candidate, runtime=time.perf_counter() - t0, status="accepted",
                           info={"path": "accept", "bound": bound, "certified_gap": (obj - bound) / obj})  # fmt: skip
    zeros, ones = confident_fixings(p, inst.K, coverage)
    res = solve_mip(inst, config, fix_zero=zeros, fix_one=ones, start=start, solver=solver)
    path, cert = "fix", bound
    if not res.feasible:
        res = solve_mip(inst, config, start=start, solver=solver)
        path = "fallback"
    elif verify:
        cert = bound if np.isfinite(bound) else -np.inf
        if certificate == "flipped" and (res.objective - cert) / res.objective > threshold:
            l_in = res.bound if np.isfinite(res.bound) else -np.inf
            cert = max(cert, min(l_in, flipped_region_bound(inst, zeros, ones, solver=solver)))
        if (res.objective - cert) / res.objective > threshold:
            full = solve_mip(inst, config, start=(res.w, res.z), solver=solver)
            if full.feasible:
                res, path = full, "verified fallback"
    out = _from_mip(res, t0, path=path, bound=bound, certificate_bound=cert)
    if out.w is None and candidate is not None:
        out.w, out.status = candidate, "repair failed, candidate kept"
    return out
