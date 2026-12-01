"""Synthetic factor-portfolio instances with controlled size, collinearity and
constraint complexity.

    from data.synthetic import SynthSpec, generate

    inst = generate(SynthSpec(n_assets=100, level="factor"), seed=0)

What is randomised per instance (ranges are fields of `SynthSpec`):

    factor loadings B     market beta ~ N(1, 0.3^2); the k-1 style columns are
                          N(0, 0.6^2) with pairwise correlation `loading_corr`
                          (the collinearity knob: at 0.99 the style columns are
                          nearly parallel and cond(B) is large)
    factor covariance     volatilities 16-20% (market) and 3-10% (styles);
                          the correlation matrix has a geometric eigenvalue
                          spectrum with ratio `factor_cond` (the singular-value knob)
    idiosyncratic risk    log-normal volatilities around 25%
    benchmark             log-normal capitalisations; `cap_sigma` sets concentration
    portfolio targets     cardinality K, minimum buy-in, position limit, factor
                          exposure bands around benchmark + tilt, an alpha floor
    constraints           level "basic":  budget, cardinality, position bounds
                          level "factor": + factor exposure bands + alpha floor
                          level "full":   + sector bands + a turnover limit
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mip.formulation import LEVELS, Instance  # noqa: E402

Range = tuple  # (low, high), sampled uniformly; a (v, v) pair fixes the value


@dataclass(frozen=True)
class SynthSpec:
    n_assets: int = 100
    n_factors: int = 6
    level: str = "factor"
    loading_corr: Range = (0.0, 0.6)
    factor_cond: Range = (2.0, 30.0)
    idio_vol: float = 0.25
    cap_sigma: Range = (0.6, 1.4)
    k_frac: Range = (0.10, 0.30)
    upper_mult: Range = (2.5, 4.0)  # position limit = upper_mult / K
    lower_mult: Range = (0.10, 0.30)  # minimum buy-in = lower_mult / K
    band: Range = (0.04, 0.12)  # exposure band half-width, in loading standard deviations
    tilt: float = 0.10  # size of the exposure tilts, same units
    n_tilts: int = 2
    alpha_tilt: Range = (0.0, 0.15)
    n_sectors: int = 8
    sector_band: Range = (0.03, 0.08)
    turnover: Range = (0.30, 0.60)
    vol_scale: float = 1.0  # multiplies every volatility (market regime)


def _u(rng: np.random.Generator, r: Range) -> float:
    return float(r[0]) if r[0] == r[1] else float(rng.uniform(r[0], r[1]))


def factor_loadings(rng: np.random.Generator, n: int, k: int, corr: float) -> np.ndarray:
    """(n, k) loadings; the k-1 style columns have pairwise correlation `corr`."""
    C = (1.0 - corr) * np.eye(k - 1) + corr * np.ones((k - 1, k - 1))
    styles = rng.standard_normal((n, k - 1)) @ np.linalg.cholesky(C).T * 0.6
    return np.column_stack([1.0 + 0.3 * rng.standard_normal(n), styles])


def factor_covariance(rng: np.random.Generator, k: int, cond: float, vol_scale: float = 1.0) -> np.ndarray:
    """Factor covariance whose correlation matrix has eigenvalue ratio about `cond`."""
    Q, _ = np.linalg.qr(rng.standard_normal((k, k)))
    eig = np.geomspace(1.0, 1.0 / cond, k)
    C = (Q * eig) @ Q.T
    s = np.sqrt(np.diag(C))
    C = C / np.outer(s, s)
    vols = np.concatenate([[rng.uniform(0.16, 0.20)], rng.uniform(0.03, 0.10, k - 1)]) * vol_scale
    return C * np.outer(vols, vols)


def _previous_portfolio(rng, b, K, lower, upper) -> np.ndarray:
    """A plausible portfolio held before the rebalance: K names drawn with
    probability rising in benchmark weight, weights near benchmark proportions,
    pushed inside the position bounds."""
    n = len(b)
    p = b**0.75
    held = rng.choice(n, size=K, replace=False, p=p / p.sum())
    w = np.zeros(n)
    raw = b[held] * np.exp(0.3 * rng.standard_normal(K))
    w[held] = project_box_simplex(raw / raw.sum(), lower[held], upper[held])
    return w


def project_box_simplex(v: np.ndarray, lo: np.ndarray, hi: np.ndarray, total: float = 1.0) -> np.ndarray:
    """Euclidean projection of v onto {x : sum x = total, lo <= x <= hi} by bisection."""
    a, c = (v - hi).min() - 1.0, (v - lo).max() + 1.0
    for _ in range(80):
        tau = 0.5 * (a + c)
        if np.clip(v - tau, lo, hi).sum() > total:
            a = tau
        else:
            c = tau
    return np.clip(v - 0.5 * (a + c), lo, hi)


def portfolio_targets(rng, spec: SynthSpec, B, b, alpha, sector=None) -> dict:
    """Random portfolio targets and constraints for a given market (B, b, alpha).

    Shared by the synthetic generator and the real-data builder, so both kinds
    of instance draw their constraints from the same distribution. Returns the
    keyword arguments of `Instance` that describe the constraints.
    """
    n, k = B.shape
    K = int(np.clip(round(n * _u(rng, spec.k_frac)), 5, n // 2))
    upper = np.full(n, min(1.0, _u(rng, spec.upper_mult) / K))
    lower = np.full(n, _u(rng, spec.lower_mult) / K)
    rows, lo, hi, kinds = [], [], [], []
    meta = {"k_frac": K / n}
    if spec.level in ("factor", "full"):
        band = _u(rng, spec.band)
        sd = B.std(axis=0)
        tilt = np.zeros(k)
        which = rng.choice(np.arange(1, k), size=min(spec.n_tilts, k - 1), replace=False)
        tilt[which] = rng.uniform(-spec.tilt, spec.tilt, len(which)) * sd[which]
        centre = B.T @ b + tilt
        for j in range(k):
            rows.append(B[:, j])
            lo.append(centre[j] - band * sd[j])
            hi.append(centre[j] + band * sd[j])
            kinds.append("factor")
        rows.append(alpha)
        lo.append(alpha @ b + _u(rng, spec.alpha_tilt) * alpha.std())
        hi.append(np.inf)
        kinds.append("alpha")
        meta |= {"band": band, "tilt": tilt.tolist()}
    w_prev = max_turnover = None
    if spec.level == "full":
        sband = _u(rng, spec.sector_band)
        for s in np.unique(sector):
            member = (sector == s).astype(float)
            rows.append(member)
            lo.append(max(0.0, member @ b - sband))
            hi.append(member @ b + sband)
            kinds.append("sector")
        w_prev = _previous_portfolio(rng, b, K, lower, upper)
        max_turnover = _u(rng, spec.turnover)
        meta |= {"sector_band": sband}
    return dict(
        K=K, lower=lower, upper=upper, A=np.array(rows).reshape(-1, n), lo=np.array(lo),
        hi=np.array(hi), row_kind=kinds, w_prev=w_prev, max_turnover=max_turnover, meta=meta,
    )  # fmt: skip


def generate(spec: SynthSpec, seed: int, name: str | None = None) -> Instance:
    """One random instance. The same (spec, seed) always gives the same instance."""
    if spec.level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}.")
    rng = np.random.default_rng(seed)
    n, k = spec.n_assets, spec.n_factors
    corr, cond = _u(rng, spec.loading_corr), _u(rng, spec.factor_cond)
    B = factor_loadings(rng, n, k, corr)
    Sigma_f = factor_covariance(rng, k, cond, spec.vol_scale)
    d = (np.exp(rng.normal(np.log(spec.idio_vol), 0.35, n)) * spec.vol_scale) ** 2
    cap_sigma = _u(rng, spec.cap_sigma)
    b = np.exp(cap_sigma * rng.standard_normal(n))
    b /= b.sum()
    # Alpha scores: partly a style characteristic, partly stock specific.
    alpha = 0.5 * (B[:, 1] - B[:, 1].mean()) / B[:, 1].std() + np.sqrt(0.75) * rng.standard_normal(n)
    sector = rng.choice(spec.n_sectors, size=n, p=rng.dirichlet(np.full(spec.n_sectors, 2.0)))
    t = portfolio_targets(rng, spec, B, b, alpha, sector)
    meta = {
        "source": "synthetic", "seed": seed, "loading_corr": corr, "factor_cond": cond,
        "cap_sigma": cap_sigma, "vol_scale": spec.vol_scale, **t.pop("meta"),
    }  # fmt: skip
    return Instance(name=name or f"syn-n{n}-{spec.level}-{seed}", B=B, Sigma_f=Sigma_f, d=d, b=b, meta=meta, **t)


def generate_many(
    n: int,
    sizes: Sequence[int],
    levels: dict | str = "factor",
    seed: int = 0,
    prefix: str = "syn",
    **spec_kwargs,
) -> list:
    """`n` instances with sizes cycled through `sizes` and levels drawn from
    `levels` (a level name, or {level: probability}). Seeds are seed, seed+1, ..."""
    rng = np.random.default_rng(seed)
    names = list(levels) if isinstance(levels, dict) else [levels]
    probs = np.array([levels[k] for k in names], dtype=float) if isinstance(levels, dict) else np.ones(1)
    base = SynthSpec(**spec_kwargs)
    out = []
    for i in range(n):
        spec = replace(base, n_assets=int(sizes[i % len(sizes)]), level=names[rng.choice(len(names), p=probs / probs.sum())])
        out.append(generate(spec, seed=seed + i, name=f"{prefix}-{i:05d}"))
    return out


def perturb(
    inst: Instance,
    what: str,
    eps: float,
    seed: int = 0,
) -> Instance:
    """A copy of `inst` with one input perturbed by relative noise of size `eps`.

    what = "exposures"   B_ij <- B_ij + eps * sd_j * N(0, 1). Band rows built from
                         the loadings move with them; the band limits stay put
                         (the portfolio manager's targets did not change).
           "covariance"  d_i <- d_i * exp(eps * N(0,1)) and Sigma_f <- D C D with
                         factor volatilities scaled by exp(eps * N(0,1)) and
                         correlations perturbed symmetrically, kept positive definite.
           "targets"     band centres shift by eps * (loading sd) * N(0, 1).
    """
    rng = np.random.default_rng(seed)
    B, Sigma_f, d = inst.B.copy(), inst.Sigma_f.copy(), inst.d.copy()
    A, lo, hi = inst.A.copy(), inst.lo.copy(), inst.hi.copy()
    sd = inst.B.std(axis=0)
    if what == "exposures":
        B = B + eps * sd * rng.standard_normal(B.shape)
        fac = [j for j, kind in enumerate(inst.row_kind) if kind == "factor"]
        for q, j in enumerate(fac):  # factor rows are the loading columns, in order
            A[j] = B[:, q]
    elif what == "covariance":
        d = d * np.exp(eps * rng.standard_normal(d.shape))
        vol = np.sqrt(np.diag(Sigma_f))
        C = Sigma_f / np.outer(vol, vol)
        E = rng.standard_normal(C.shape)
        C = C + eps * 0.5 * (E + E.T)
        np.fill_diagonal(C, 1.0)
        lam, V = np.linalg.eigh(C)
        C = (V * np.clip(lam, 1e-4, None)) @ V.T
        s = np.sqrt(np.diag(C))
        C = C / np.outer(s, s)
        vol = vol * np.exp(eps * rng.standard_normal(vol.shape))
        Sigma_f = C * np.outer(vol, vol)
    elif what == "targets":
        for j, kind in enumerate(inst.row_kind):
            if kind in ("factor", "alpha"):
                shift = eps * inst.A[j].std() * rng.standard_normal()
                lo[j] += shift
                hi[j] += shift
    else:
        raise ValueError("what must be 'exposures', 'covariance' or 'targets'.")
    return Instance(
        name=f"{inst.name}~{what}{eps:g}", B=B, Sigma_f=Sigma_f, d=d, b=inst.b, K=inst.K,
        lower=inst.lower, upper=inst.upper, A=A, lo=lo, hi=hi, row_kind=list(inst.row_kind),
        w_prev=inst.w_prev, max_turnover=inst.max_turnover,
        meta={**inst.meta, "perturbed": what, "eps": eps},
    )  # fmt: skip
