"""Error measures of Section 4 of the proposal, computed the same way for every method.

    evaluate()      one row of metrics for a candidate portfolio against the reference
    conditioning()  condition numbers of an instance and of its optimal KKT system
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mip.formulation import Instance, Label, check, objective

FEAS_TOL = 1e-5  # weights are fractions of the portfolio: 1e-5 is a tenth of a basis point


@dataclass
class Outcome:
    """What a method returned for one instance.

    w        weights, or None when the method produced no portfolio
    z        the method's discrete decision if it reports one separately from w
             (raw network outputs); otherwise the held names are those with w > 0
    runtime  wall-clock seconds spent inside the method (solver calls, model
             construction); network inference is timed by the caller
    """

    w: np.ndarray | None
    z: np.ndarray | None = None
    runtime: float = 0.0
    status: str = ""
    nodes: int = 0
    info: dict = field(default_factory=dict)


def evaluate(inst: Instance, label: Label, w: np.ndarray | None, z: np.ndarray | None = None, tol: float = FEAS_TOL) -> dict:
    """Metrics of a candidate against the reference solution.

    Approximation accuracy (Experiment 1)
        E_w            ||w - w*||_2 / max(||w*||_2, eps)
        decision_acc   share of inclusion decisions equal to the reference
        support_f1     F1 score of the set of names held (most z are 0, so
                       accuracy alone flatters every method)
        jaccard        |S n S*| / |S u S*|
        gap            (objective - objective*) / objective*
        te, te_ref     ex-ante tracking error in percent
    Constraint satisfaction (Experiment 2)
        budget, negative, upper, min_buy, link, band, turnover, cardinality
        (see `mip.formulation.check`), max_violation and
        feasible = everything within `tol`
    """
    row = {"found": w is not None, "objective_ref": label.objective, "te_ref": float(np.sqrt(label.objective))}
    if w is None:
        row |= {"feasible": False, "E_w": np.nan, "gap": np.nan, "objective": np.nan}
        return row
    w = np.asarray(w, dtype=float)
    ck = check(inst, w, z, tol=tol)
    held = (np.asarray(z) > 0.5) if z is not None else (w > 1e-7)
    ref = label.z > 0.5
    tp = float(np.sum(held & ref))
    obj = objective(inst, w)
    row |= {
        "E_w": float(np.linalg.norm(w - label.w) / max(np.linalg.norm(label.w), 1e-12)),
        "decision_acc": float(np.mean(held == ref)),
        "support_precision": tp / max(float(held.sum()), 1.0),
        "support_recall": tp / max(float(ref.sum()), 1.0),
        "support_f1": 2 * tp / max(float(held.sum() + ref.sum()), 1.0),
        "jaccard": tp / max(float(np.sum(held | ref)), 1.0),
        "wrong_names": float(np.sum(held != ref)),
        "objective": obj,
        "gap": (obj - label.objective) / label.objective,
        "te": float(np.sqrt(max(obj, 0.0))),
        **ck,
    }
    return row


def conditioning(inst: Instance, w: np.ndarray | None = None, tol: float = 1e-7) -> dict:
    """Condition numbers that describe how hard an instance is numerically.

        cond_B        2-norm condition number of the loading matrix (collinearity)
        cond_Sigma_f  of the factor covariance
        cond_Sigma    of the full asset covariance
    and, when an optimal `w` is given, for the QP restricted to its support S:
        cond_Sigma_SS of the covariance of the names held
        cond_KKT      of the KKT matrix [[2 Sigma_SS, C_A'], [C_A, 0]] with the
                      active constraints C_A (budget, bands and bounds at their limit)
        jac_targets   spectral norm of d w_S / d(active band limits): how far the
                      optimal weights move per unit change in an exposure target.
                      This is the OptNet [5] Jacobian of the fixed-support QP.
    """
    with np.errstate(all="ignore"):
        out = {
            "cond_B": float(np.linalg.cond(inst.B)),
            "cond_Sigma_f": float(np.linalg.cond(inst.Sigma_f)),
            "cond_Sigma": float(np.linalg.cond(inst.Sigma)),
        }
        if w is None:
            return out
        S = np.flatnonzero(np.asarray(w) > tol)
        ws = np.asarray(w)[S]
        Sig = inst.Sigma[np.ix_(S, S)]
        rows, is_band = [np.ones(len(S))], [False]
        for j in range(inst.m):
            v = inst.A[j] @ w
            if abs(v - inst.lo[j]) <= tol * max(1, abs(v)) or abs(v - inst.hi[j]) <= tol * max(1, abs(v)):
                rows.append(inst.A[j, S])
                is_band.append(True)
        for q, i in enumerate(S):
            if ws[q] <= inst.lower[i] + tol or ws[q] >= inst.upper[i] - tol:
                e = np.zeros(len(S))
                e[q] = 1.0
                rows.append(e)
                is_band.append(False)
        C = np.array(rows)
        ns, ma = len(S), C.shape[0]
        Kkt = np.block([[2 * Sig, C.T], [C, np.zeros((ma, ma))]])
        out |= {"cond_Sigma_SS": float(np.linalg.cond(Sig)), "cond_KKT": float(np.linalg.cond(Kkt)), "n_active": ma}
        band_cols = ns + np.flatnonzero(is_band)
        if len(band_cols):
            try:
                inv = np.linalg.pinv(Kkt)
                out["jac_targets"] = float(np.linalg.norm(inv[:ns][:, band_cols], 2))
            except np.linalg.LinAlgError:
                out["jac_targets"] = np.nan
        else:
            out["jac_targets"] = 0.0
    return out


def primal_integral(trajectory: list, best: float, horizon: float) -> float:
    """Area under the primal-gap curve up to `horizon` seconds (lower is better).

    The gap is 1 before the first incumbent and (obj - best) / obj afterwards,
    so the integral rewards finding good solutions early and does not depend on
    an arbitrary time cut-off (Paulus & Krause [3], Eq. 4).
    """
    t_prev, gap, area = 0.0, 1.0, 0.0
    for t, obj, *_ in trajectory:
        if t >= horizon:
            break
        area += gap * (t - t_prev)
        t_prev, gap = t, max(0.0, (obj - best) / max(abs(obj), 1e-12))
    return area + gap * (horizon - t_prev)
