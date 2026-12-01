"""Turn an `Instance` into the tensors the networks read.

The instance is encoded as a bipartite graph in the style of Nair et al. [1]
and Han et al. [2]: one node per asset (its two decision variables w_i and z_i
share a node) and one node per "row". Rows are the constraints and, because
the objective here is quadratic rather than linear, also the k rotated risk
factors whose squared exposures make up the factor variance:

    budget        sum w = 1                         edge weight 1
    cardinality   sum z <= K                        edge weight 1
    factor (k)    exposure band on factor j         standardised loading
    alpha         alpha floor                       standardised alpha score
    sector (<=12) sector band                       membership (0 / 1)
    risk (k)      y_j = R_j'(w - b) in the objective  risk loading / median idio vol
    turnover      turnover limit                    K * previous weight

Rows live in fixed slots (absent rows are masked), so the same arrays also
feed the feed-forward baseline. Every feature is scale free: multiplying all
variances by a constant, or relabelling the assets, leaves the optimal
portfolio and the encoding unchanged.
"""

from __future__ import annotations

import numpy as np
import torch

from mip.formulation import Instance

N_FACTORS = 6
MAX_SECTORS = 12
ROW_TYPES = ("budget", "cardinality", "factor", "alpha", "sector", "risk", "turnover")
# slot layout: budget | cardinality | factor x k | alpha | sector x MAX_SECTORS | risk x k | turnover
SLOT_TYPE = (
    ["budget", "cardinality"] + ["factor"] * N_FACTORS + ["alpha"] + ["sector"] * MAX_SECTORS
    + ["risk"] * N_FACTORS + ["turnover"]
)  # fmt: skip
N_ROWS = len(SLOT_TYPE)
_FIRST = {t: SLOT_TYPE.index(t) for t in ROW_TYPES}
ASSET_FEATURES = (
    "log_rel_bench", "bench_x_K", "rel_idio_vol", "log_rel_excl_cost", "rank_bench", "rank_excl_cost",
    "upper_x_K", "lower_x_K", "bench_over_upper", "factor_risk_share", "beta_to_bench", "K_over_N",
    "has_prev", "prev_x_K", "held_prev",
    "has_relax", "relax_z", "relax_w_x_K",  # optional: solution of the continuous relaxation
)  # fmt: skip
N_ASSET = len(ASSET_FEATURES)
N_ROW = len(ROW_TYPES) + 6


def _rank(x: np.ndarray) -> np.ndarray:
    return (np.argsort(np.argsort(x)) + 0.5) / len(x)


def encode(inst: Instance, relax: tuple | None = None) -> dict:
    """Numpy encoding of one instance.

    asset (N, N_ASSET), row (N_ROWS, N_ROW), edge (N_ROWS, N), mask (N_ROWS, N),
    plus the raw arrays the constraint-aware losses need.

    `relax` = (z, w) of the continuous relaxation adds it as asset features,
    as Gasse et al. and Nair et al. [1] feed the LP solution to their networks.
    Without it the three relaxation features are zero.
    """
    if inst.k != N_FACTORS:
        raise ValueError(f"The encoder expects {N_FACTORS} factors, got {inst.k}.")
    n, K = inst.n, inst.K
    b, d, R = inst.b, inst.d, inst.R
    with np.errstate(all="ignore"):
        sig_b = R @ (R.T @ b) + d * b
        fac_var = np.sum(R * R, axis=1)
    med_vol = np.sqrt(np.median(d))
    excl = d * b * b  # objective cost of leaving asset i out
    has_prev = inst.w_prev is not None
    wp = inst.w_prev if has_prev else np.zeros(n)
    asset = np.column_stack([
        np.clip(np.log(n * b + 1e-12), -6, 4) / 2,
        np.clip(K * b, 0, 5),
        np.sqrt(d) / med_vol - 1,
        np.clip(np.log(excl / excl.mean() + 1e-12), -9, 6) / 3,
        _rank(b),
        _rank(excl),
        np.clip(K * inst.upper, 0, 5) / 5,
        K * inst.lower,
        np.clip(b / inst.upper, 0, 3),
        fac_var / (fac_var + d),
        sig_b / (b @ sig_b) - 1,
        np.full(n, K / n),
        np.full(n, float(has_prev)),
        np.clip(K * wp, 0, 5),
        (wp > 0).astype(float),
        np.full(n, float(relax is not None)),
        np.clip(relax[0], 0, 1) if relax is not None else np.zeros(n),
        np.clip(K * relax[1], 0, 5) if relax is not None else np.zeros(n),
    ])  # fmt: skip

    row = np.zeros((N_ROWS, N_ROW))
    edge = np.zeros((N_ROWS, n))
    mask = np.zeros((N_ROWS, n))

    def put(slot: int, kind: str, coef: np.ndarray, feats=(), edge_mask=None) -> None:
        row[slot, ROW_TYPES.index(kind)] = 1.0
        row[slot, len(ROW_TYPES) : len(ROW_TYPES) + len(feats)] = feats
        edge[slot] = coef
        mask[slot] = 1.0 if edge_mask is None else edge_mask

    put(_FIRST["budget"], "budget", np.ones(n))
    put(_FIRST["cardinality"], "cardinality", np.ones(n), [K / n])

    counts = {"factor": 0, "alpha": 0, "sector": 0}
    sectors = []
    for j, kind in enumerate(inst.row_kind):
        a, lo, hi = inst.A[j], inst.lo[j], inst.hi[j]
        ab = a @ b
        if kind == "sector":
            sectors.append((ab, a, lo, hi))
            continue
        s = a.std() + 1e-12
        feats = [
            10 * np.clip((lo - ab) / s, -1, 1) if np.isfinite(lo) else 0.0,
            10 * np.clip((hi - ab) / s, -1, 1) if np.isfinite(hi) else 0.0,
            float(np.isfinite(lo)), float(np.isfinite(hi)),
            (ab - a.mean()) / s,
        ]  # fmt: skip
        put(_FIRST[kind] + counts[kind], kind, (a - a.mean()) / s, feats)
        counts[kind] += 1
    for q, (ab, a, lo, hi) in enumerate(sorted(sectors, key=lambda t: -t[0])[:MAX_SECTORS]):
        put(_FIRST["sector"] + q, "sector", a, [10 * (lo - ab), 10 * (hi - ab), 1.0, 1.0, ab], edge_mask=(a != 0))
    order = np.argsort(-np.sum(R * R, axis=0))  # largest risk factor first
    total = np.sum(R * R) + 1e-12
    for q, j in enumerate(order):
        r = R[:, j]
        put(_FIRST["risk"] + q, "risk", (r - r.mean()) / med_vol, [np.sum(r * r) / total, (r @ b - r.mean()) / med_vol])
    if inst.has_turnover:
        put(_FIRST["turnover"], "turnover", K * wp, [inst.max_turnover], edge_mask=(wp > 0))

    # Raw quantities for the constraint-aware losses (band rows padded to a fixed count).
    max_bands = N_FACTORS + 1 + MAX_SECTORS
    A = np.zeros((max_bands, n))
    lo, hi, scale = np.full(max_bands, -1e9), np.full(max_bands, 1e9), np.ones(max_bands)
    m = min(inst.m, max_bands)
    A[:m] = inst.A[:m]
    lo[:m] = np.where(np.isfinite(inst.lo[:m]), inst.lo[:m], -1e9)
    hi[:m] = np.where(np.isfinite(inst.hi[:m]), inst.hi[:m], 1e9)
    scale[:m] = [0.1 if kind == "sector" else inst.A[j].std() + 1e-12 for j, kind in enumerate(inst.row_kind[:m])]
    return {
        "asset": asset, "row": row, "edge": edge, "mask": mask,
        "K": float(K), "upper": inst.upper, "lower": inst.lower, "b": b,
        "A": A, "lo": lo, "hi": hi, "band_scale": scale,
        "R": R / med_vol, "d": d / med_vol**2,
    }  # fmt: skip


_BATCH_KEYS = ("asset", "row", "edge", "mask", "upper", "lower", "b", "A", "lo", "hi", "band_scale", "R", "d")


def collate(encoded: list, targets: list | None = None, device: str = "cpu") -> dict:
    """Stack same-size encodings (and optional (z, marginals, w) targets) into tensors."""
    f = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)  # noqa: E731
    batch = {k: f(np.stack([e[k] for e in encoded])) for k in _BATCH_KEYS}
    batch["K"] = f([e["K"] for e in encoded])
    if targets is not None:
        batch["z"] = f(np.stack([t[0] for t in targets]))
        batch["marginal"] = f(np.stack([t[1] for t in targets]))
        batch["w"] = f(np.stack([t[2] for t in targets]))
    return batch
