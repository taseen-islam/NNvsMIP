"""The optimization problem studied in this project.

Factor-based index tracking with discrete trading decisions. Given a benchmark
`b`, a factor risk model  Sigma = B Sigma_f B' + diag(d)  and a limit of `K`
names, choose weights `w` and inclusion indicators `z`:

    minimize    OBJ_SCALE * (w - b)' Sigma (w - b)          (tracking variance)
    subject to  sum_i w_i = 1                               (budget)
                sum_i z_i <= K                              (cardinality)
                lower_i z_i <= w_i <= upper_i z_i           (min buy-in, max position)
                lo <= A w <= hi                             (factor / alpha / sector bands)
                0.5 * sum_i |w_i - w_prev_i| <= max_turnover   (optional)
                z_i in {0, 1}

OBJ_SCALE = 1e4 expresses the variance in percent squared, so
sqrt(objective) is the ex-ante tracking error in percent. The objective is
strictly positive whenever K < N (every excluded name costs d_i b_i^2), which
keeps relative optimality gaps well defined.

Everything in the project (CPLEX, the neural networks, the hybrids) is scored
with `objective` and `check` from this module, never with a solver's own
reported numbers.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

OBJ_SCALE = 1e4
ROW_KINDS = ("factor", "alpha", "sector")
LEVELS = ("basic", "factor", "full")


@dataclass
class Instance:
    """One optimization instance. Arrays are aligned with the asset order.

    B         (N, k) factor loadings
    Sigma_f   (k, k) annualised factor covariance
    d         (N,)   annualised idiosyncratic variances, > 0
    b         (N,)   benchmark weights, sum to 1
    K         maximum number of names held
    lower     (N,)   minimum weight of a held name
    upper     (N,)   maximum weight of a name
    A, lo, hi (m, N), (m,), (m,) linear bands  lo <= A w <= hi  (+-inf allowed)
    row_kind  kind of each band row: "factor", "alpha" or "sector"
    w_prev    (N,) previous weights, or None
    max_turnover  one-way turnover limit against w_prev, or None
    meta      generator parameters, dates, tickers, ...
    """

    name: str
    B: np.ndarray
    Sigma_f: np.ndarray
    d: np.ndarray
    b: np.ndarray
    K: int
    lower: np.ndarray
    upper: np.ndarray
    A: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    row_kind: list = field(default_factory=list)
    w_prev: np.ndarray | None = None
    max_turnover: float | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        f = lambda x: np.ascontiguousarray(x, dtype=float)  # noqa: E731
        self.B, self.Sigma_f, self.d, self.b = f(self.B), f(self.Sigma_f), f(self.d), f(self.b)
        n = self.b.shape[0]
        self.lower = np.full(n, float(self.lower)) if np.isscalar(self.lower) else f(self.lower)
        self.upper = np.full(n, float(self.upper)) if np.isscalar(self.upper) else f(self.upper)
        self.A = f(self.A).reshape(-1, n)
        self.lo, self.hi = f(self.lo).ravel(), f(self.hi).ravel()
        self.K = int(self.K)
        if self.w_prev is not None:
            self.w_prev = f(self.w_prev)
        if not (len(self.row_kind) == self.A.shape[0] == len(self.lo) == len(self.hi)):
            raise ValueError("A, lo, hi and row_kind must describe the same rows.")
        if self.has_turnover and self.w_prev is None:
            raise ValueError("max_turnover needs w_prev.")
        self._R = None
        self._Sigma = None

    # ---- sizes ----------------------------------------------------------- #
    @property
    def n(self) -> int:
        return self.b.shape[0]

    @property
    def k(self) -> int:
        return self.B.shape[1]

    @property
    def m(self) -> int:
        return self.A.shape[0]

    @property
    def has_turnover(self) -> bool:
        return self.max_turnover is not None

    @property
    def level(self) -> str:
        """Constraint complexity: basic < factor < full."""
        if self.has_turnover or "sector" in self.row_kind:
            return "full"
        return "factor" if self.m else "basic"

    # ---- risk model ------------------------------------------------------ #
    @property
    def R(self) -> np.ndarray:
        """(N, k) risk loadings with  B Sigma_f B' = R R'.

        The eigen-decomposition of Sigma_f rotates the factors so that the
        factor part of the variance is a plain sum of squares, sum_j (R_j' x)^2.
        """
        if self._R is None:
            lam, V = np.linalg.eigh(self.Sigma_f)
            self._R = self.B @ (V * np.sqrt(np.clip(lam, 0.0, None)))
        return self._R

    @property
    def Sigma(self) -> np.ndarray:
        if self._Sigma is None:
            with np.errstate(all="ignore"):  # spurious Accelerate BLAS warnings (numpy 2.0)
                self._Sigma = self.R @ self.R.T + np.diag(self.d)
        return self._Sigma

    # ---- evaluation ------------------------------------------------------ #
    def objective(self, w: np.ndarray) -> float:
        return objective(self, w)

    def tracking_error(self, w: np.ndarray) -> float:
        """Ex-ante annualised tracking error in percent."""
        return float(np.sqrt(max(objective(self, w), 0.0)))

    def __getstate__(self):
        s = self.__dict__.copy()
        s["_R"] = s["_Sigma"] = None  # derived; keeps pickles small
        return s


def objective(inst: Instance, w: np.ndarray) -> float:
    """OBJ_SCALE * (w - b)' Sigma (w - b), computed through the factor structure."""
    x = np.asarray(w, dtype=float) - inst.b
    with np.errstate(all="ignore"):
        y = inst.R.T @ x
    return float(OBJ_SCALE * (y @ y + np.sum(inst.d * x * x)))


def support_of(w: np.ndarray, hold_tol: float = 1e-7) -> np.ndarray:
    """Boolean mask of the names held."""
    return np.asarray(w) > hold_tol


def check(
    inst: Instance,
    w: np.ndarray,
    z: np.ndarray | None = None,
    tol: float = 1e-6,
    hold_tol: float = 1e-7,
) -> dict:
    """Constraint residuals of a candidate solution.

    If `z` is None the names held are those with w_i > hold_tol. If `z` is
    given (for example a network's rounded inclusion output) it is used as the
    discrete decision, and weight placed on names with z_i = 0 is reported as
    a linking violation.

    Returns the largest violation of each constraint group (0 when satisfied):
        budget       |sum w - 1|                                (equality residual)
        negative     largest negative weight
        upper        largest excess over the position limit
        min_buy      largest shortfall below the minimum buy-in among held names
        link         largest weight on a name with z_i = 0
        band         largest violation of  lo <= A w <= hi
        turnover     excess one-way turnover
        cardinality  number of names held beyond K               (an integer)
    plus `max_violation` (largest of the continuous ones), `n_held` and
    `feasible` (everything within `tol` and cardinality satisfied).
    """
    w = np.asarray(w, dtype=float)
    if z is None:
        held = w > hold_tol
        link = 0.0
    else:
        held = np.asarray(z) > 0.5
        link = float(np.max(np.where(held, 0.0, np.abs(w)), initial=0.0))
    out = {
        "budget": float(abs(w.sum() - 1.0)),
        "negative": float(max(0.0, -w.min())),
        "upper": float(np.max(np.clip(w - inst.upper, 0.0, None), initial=0.0)),
        "min_buy": float(np.max(np.where(held, np.clip(inst.lower - w, 0.0, None), 0.0), initial=0.0)),
        "link": link,
        "band": 0.0,
        "turnover": 0.0,
    }
    if inst.m:
        with np.errstate(all="ignore"):
            aw = inst.A @ w
        out["band"] = float(np.max(np.maximum(inst.lo - aw, aw - inst.hi).clip(min=0.0), initial=0.0))
    if inst.has_turnover:
        out["turnover"] = float(max(0.0, 0.5 * np.abs(w - inst.w_prev).sum() - inst.max_turnover))
    n_held = int(held.sum())
    out["max_violation"] = max(out.values())
    out["cardinality"] = max(0, n_held - inst.K)
    out["n_held"] = n_held
    out["feasible"] = bool(out["max_violation"] <= tol and out["cardinality"] == 0)
    return out


def band_slack(inst: Instance, w: np.ndarray) -> np.ndarray:
    """Signed distance of A w outside its band (0 inside), one value per row."""
    aw = inst.A @ np.asarray(w, dtype=float)
    return np.maximum(inst.lo - aw, 0.0) - np.maximum(aw - inst.hi, 0.0)


# ---- datasets ----------------------------------------------------------- #
@dataclass
class Label:
    """Reference solution of an instance (from the CPLEX reference solver).

    `pool` holds the distinct feasible supports CPLEX visited, as
    (objective, z) pairs, best first. `marginals` are the inclusion targets
    built from the pool (see `pool_marginals`).
    """

    w: np.ndarray
    z: np.ndarray
    objective: float
    bound: float
    gap: float
    status: str
    proven_optimal: bool
    runtime: float
    nodes: int
    pool: list = field(default_factory=list)
    marginals: np.ndarray | None = None
    retries: int = 0  # solves repeated after a CPLEX numerical failure
    relax_z: np.ndarray | None = None  # continuous (perspective) relaxation: inclusion values,
    relax_w: np.ndarray | None = None  # weights
    relax_bound: float = float("nan")  # and its optimal value, a lower bound on `objective`


def pool_marginals(pool: Sequence, best: float, temperature: float = 0.01) -> np.ndarray:
    """Inclusion marginals from a solution pool (Nair et al. [1], Han et al. [2]).

    Each feasible solution gets weight  exp(-(obj - best) / (temperature * best)),
    so a solution `temperature` (1%) worse than the best counts e^-1 as much.
    Dividing by the best objective makes the weights scale-free. The marginal
    of asset i is the weighted share of solutions that hold it.
    """
    objs = np.array([o for o, _ in pool], dtype=float)
    zs = np.array([z for _, z in pool], dtype=float)
    wts = np.exp(-(objs - best) / (temperature * max(abs(best), 1e-12)))
    return (wts[:, None] * zs).sum(axis=0) / wts.sum()


def save_dataset(path: str | Path, instances: list, labels: list | None = None, info: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump({"instances": instances, "labels": labels, "info": info or {}}, fh, protocol=4)


def load_dataset(path: str | Path) -> dict:
    with open(path, "rb") as fh:
        return pickle.load(fh)
