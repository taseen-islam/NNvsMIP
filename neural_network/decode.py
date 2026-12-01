"""From network outputs to a portfolio, without a MIP solver.

The decoders form the "constraint-aware" ladder of the paper. Each takes the
inclusion probabilities `p` and the raw predicted weights `w` of one instance.

    raw       z = 1[p > 0.5], w as predicted. Nothing is enforced.
    project   hold the K most probable names; project the predicted weights
              onto {sum w = 1, lower <= w <= upper}. Budget, cardinality,
              minimum buy-in and position limits hold by construction; factor,
              sector and turnover constraints do not.
    qp        hold the K most probable names; the QP layer (`qp_layer.py`)
              finds the optimal weights on that support. Every constraint
              holds whenever the support admits a feasible portfolio.
    sample    like `qp`, but several supports are drawn from the predicted
              distribution (Gumbel top-K), all are solved in one batch and the
              best feasible one is kept (the sample-and-filter step of
              Ranabhat et al. [4]).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from data.synthetic import project_box_simplex
from mip.formulation import Instance, objective

from .qp_layer import solve_supports


@dataclass
class Decoded:
    w: np.ndarray | None
    z: np.ndarray | None
    found: bool  # the decoder produced a portfolio
    iterations: int = 0  # ADMM iterations of the solve that was kept
    candidates: int = 1  # supports tried


def top_k(p: np.ndarray, K: int) -> np.ndarray:
    """Indices of the K largest probabilities, in increasing index order."""
    return np.sort(np.argsort(-p, kind="stable")[:K])


def _z_of(n: int, idx: np.ndarray) -> np.ndarray:
    z = np.zeros(n)
    z[idx] = 1.0
    return z


def decode_raw(inst: Instance, p: np.ndarray, w: np.ndarray) -> Decoded:
    return Decoded(w=np.asarray(w, float), z=(p > 0.5).astype(float), found=True)


def decode_project(inst: Instance, p: np.ndarray, w: np.ndarray) -> Decoded:
    idx = top_k(p, inst.K)
    out = np.zeros(inst.n)
    out[idx] = project_box_simplex(w[idx], inst.lower[idx], inst.upper[idx])
    return Decoded(w=out, z=_z_of(inst.n, idx), found=True)


def decode_qp(inst: Instance, p: np.ndarray, w: np.ndarray | None = None, warm_start: bool = True) -> Decoded:
    idx = top_k(p, inst.K)
    sol = solve_supports(inst, [idx], w_start=w if warm_start else None)[0]
    return Decoded(w=sol.w, z=_z_of(inst.n, idx) if sol.w is not None else None, found=sol.w is not None,
                   iterations=sol.iterations)  # fmt: skip


def sample_supports(p: np.ndarray, K: int, n_samples: int, temperature: float, rng: np.random.Generator) -> list:
    """Distinct supports: the top-K set first, then Gumbel-perturbed top-K sets."""
    logit = np.log(np.clip(p, 1e-9, 1 - 1e-9)) - np.log(np.clip(1 - p, 1e-9, 1 - 1e-9))
    seen, out = set(), []
    for s in range(n_samples * 4):
        score = logit if s == 0 else logit / temperature + rng.gumbel(size=p.shape)
        idx = top_k(score, K)
        key = idx.tobytes()
        if key not in seen:
            seen.add(key)
            out.append(idx)
        if len(out) == n_samples:
            break
    return out


def decode_sample(
    inst: Instance,
    p: np.ndarray,
    w: np.ndarray | None = None,
    n_samples: int = 16,
    temperature: float = 1.0,
    seed: int = 0,
) -> Decoded:
    supports = sample_supports(p, inst.K, n_samples, temperature, np.random.default_rng(seed))
    sols = solve_supports(inst, supports, w_start=w)
    best, best_obj = None, np.inf
    for idx, sol in zip(supports, sols):
        if sol.w is None:
            continue
        obj = objective(inst, sol.w)
        if obj < best_obj:
            best, best_obj = (idx, sol), obj
    if best is None:
        return Decoded(w=None, z=None, found=False, candidates=len(supports))
    idx, sol = best
    return Decoded(w=sol.w, z=_z_of(inst.n, idx), found=True, iterations=sol.iterations, candidates=len(supports))


DECODERS = {"raw": decode_raw, "project": decode_project, "qp": decode_qp, "sample": decode_sample}
