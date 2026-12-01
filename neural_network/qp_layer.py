"""A solver-free constraint layer: the weights of a fixed set of names.

Once the names to hold are chosen, the best weights solve a small convex QP
(n = number of names held). This module solves it without CPLEX, with the
operator-splitting method of OSQP (ADMM) written in PyTorch:

    minimize 0.5 x'Px + q'x   subject to   lb <= C x <= ub

    x~   = (P + sigma I + C' diag(rho) C)^-1 (sigma x - q + C'(rho z - y))
    x    = alpha x~ + (1 - alpha) x
    z+   = clip(alpha C x~ + (1 - alpha) z + y / rho, lb, ub)
    y    = y + rho (alpha C x~ + (1 - alpha) z - z+)

Every step is a batched tensor operation, so many candidate supports are
solved at once and the whole solve is differentiable (the unrolled-solver
construction of OptNet [5] and Sambharya et al. [6]). The matrix is factorised
once per penalty value; `rho` is rebalanced from the primal and dual residuals.

A final "polish" step guesses the active constraints from the ADMM duals and
solves the resulting KKT system exactly, which turns a 1e-6 accurate iterate
into a solution accurate to rounding error.

Scaling. Variables are x = K w (so they are O(1)), the objective is divided by
the mean diagonal of the Hessian and every constraint row has unit norm.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from mip.formulation import OBJ_SCALE, Instance

BIG = 1e20


def support_qp_data(inst: Instance, idx: np.ndarray) -> dict:
    """Matrices of the fixed-support QP in scaled variables.

    Variables: x = K * w[idx], followed by t = K * |w[idx] - w_prev[idx]| when
    the instance has a turnover limit. Constraint rows: budget, bands, box
    (identity), then the turnover rows.
    """
    idx = np.asarray(idx, dtype=int)
    ns, K = len(idx), float(inst.K)
    R, d, b = inst.R, inst.d, inst.b
    Rs = R[idx]
    with np.errstate(all="ignore"):
        Sigma_ss = Rs @ Rs.T + np.diag(d[idx])
        g = Rs @ (R.T @ b) + d[idx] * b[idx]
    P = 2 * OBJ_SCALE * Sigma_ss / K**2
    q = -2 * OBJ_SCALE * g / K
    eta = float(np.mean(np.diag(P)))
    P, q = P / eta, q / eta

    rows, lb, ub = [np.ones(ns) / np.sqrt(ns)], [K / np.sqrt(ns)], [K / np.sqrt(ns)]
    for j in range(inst.m):
        a = inst.A[j, idx]
        s = np.linalg.norm(a)
        if s < 1e-14:  # no held name touches this row (e.g. an empty sector): 0 must lie in the band
            a, s = np.zeros(ns), 1.0
        rows.append(a / s)
        lb.append(K * inst.lo[j] / s if np.isfinite(inst.lo[j]) else -BIG)
        ub.append(K * inst.hi[j] / s if np.isfinite(inst.hi[j]) else BIG)
    C = np.vstack(rows + [np.eye(ns)])
    lb = np.concatenate([lb, K * inst.lower[idx]])
    ub = np.concatenate([ub, K * inst.upper[idx]])
    if inst.has_turnover:
        wp = inst.w_prev
        sold = wp.sum() - wp[idx].sum()
        nt = ns
        Z = np.zeros((C.shape[0], nt))
        eye = np.eye(ns)
        s2, sn = np.sqrt(2.0), np.sqrt(nt)
        C = np.block([
            [C, Z],
            [eye / s2, -eye / s2],            # x_i - t_i <= K wp_i
            [-eye / s2, -eye / s2],           # -x_i - t_i <= -K wp_i
            [np.zeros((1, ns)), np.ones((1, nt)) / sn],   # sum t <= K (2 T - sold)
            [np.zeros((nt, ns)), np.eye(nt)],             # t >= 0
        ])  # fmt: skip
        lb = np.concatenate([lb, np.full(2 * ns + 1, -BIG), np.zeros(nt)])
        ub = np.concatenate([
            ub, K * wp[idx] / s2, -K * wp[idx] / s2, [K * (2 * inst.max_turnover - sold) / sn], np.full(nt, BIG),
        ])  # fmt: skip
        P = np.block([[P, np.zeros((ns, nt))], [np.zeros((nt, ns)), np.zeros((nt, nt))]])
        q = np.concatenate([q, np.zeros(nt)])
    return {"P": P, "q": q, "C": C, "lb": lb, "ub": ub, "ns": ns, "K": K, "idx": idx}


@dataclass
class ADMMResult:
    x: torch.Tensor
    y: torch.Tensor
    iterations: torch.Tensor  # (B,) iterations until the stopping test first held
    r_prim: torch.Tensor
    r_dual: torch.Tensor
    converged: torch.Tensor


def admm(
    P: torch.Tensor,
    q: torch.Tensor,
    C: torch.Tensor,
    lb: torch.Tensor,
    ub: torch.Tensor,
    x0: torch.Tensor | None = None,
    rho: float = 0.3,
    sigma: float = 1e-6,
    alpha: float = 1.6,
    max_iter: int = 2000,
    eps: float = 1e-7,
    check_every: int = 20,
    stall_after: int = 400,
) -> ADMMResult:
    """Batched OSQP iteration. P (B,n,n), q (B,n), C (B,m,n), lb / ub (B,m).

    A problem whose primal residual is still above 1e-3 after `stall_after`
    iterations and has not halved over the last 200 is treated as infeasible
    and dropped from the stopping test (its `converged` flag stays False).
    """
    B, m, n = C.shape
    eye = torch.eye(n, dtype=P.dtype)
    is_eq = (ub - lb).abs() < 1e-9
    scale = torch.where(is_eq, torch.full_like(lb, 1e3), torch.ones_like(lb))
    rho_b = torch.full((B, 1), rho, dtype=P.dtype)
    Ct = C.transpose(1, 2)

    def factor(rho_b):
        rv = rho_b * scale
        M = P + sigma * eye + Ct @ (rv[:, :, None] * C)
        return torch.linalg.inv(M), rv

    Minv, rv = factor(rho_b)
    x = torch.zeros(B, n, dtype=P.dtype) if x0 is None else x0.clone()
    z = torch.minimum(torch.maximum((C @ x[..., None]).squeeze(-1), lb), ub)
    y = torch.zeros(B, m, dtype=P.dtype)
    done = torch.zeros(B, dtype=torch.bool)
    stalled = torch.zeros(B, dtype=torch.bool)
    history: dict = {}
    iters = torch.full((B,), max_iter, dtype=torch.long)
    r_p = r_d = torch.full((B,), float("inf"), dtype=P.dtype)
    for it in range(1, max_iter + 1):
        rhs = sigma * x - q + (Ct @ (rv * z - y)[..., None]).squeeze(-1)
        xt = (Minv @ rhs[..., None]).squeeze(-1)
        zt = (C @ xt[..., None]).squeeze(-1)
        x = alpha * xt + (1 - alpha) * x
        zh = alpha * zt + (1 - alpha) * z
        z_new = torch.minimum(torch.maximum(zh + y / rv, lb), ub)
        y = y + rv * (zh - z_new)
        z = z_new
        if it % check_every == 0 or it == max_iter:
            Cx = (C @ x[..., None]).squeeze(-1)
            Px = (P @ x[..., None]).squeeze(-1)
            Cty = (Ct @ y[..., None]).squeeze(-1)
            r_p = (Cx - z).abs().amax(1)
            r_d = (Px + q + Cty).abs().amax(1)
            n_p = torch.maximum(Cx.abs().amax(1), z.abs().amax(1)).clamp(min=1e-12)
            n_d = torch.maximum(torch.maximum(Px.abs().amax(1), Cty.abs().amax(1)), q.abs().amax(1)).clamp(min=1e-12)
            ok = (r_p <= eps + eps * n_p) & (r_d <= eps + eps * n_d)
            iters = torch.where(ok & ~done, torch.full_like(iters, it), iters)
            done = done | ok
            history[it] = r_p
            if it >= stall_after and (it - 200) in history:
                stuck = (~done) & (r_p > 1e-3) & (r_p > 0.5 * history[it - 200])
                iters = torch.where(stuck & ~stalled, torch.full_like(iters, it), iters)
                stalled = stalled | stuck
            if bool((done | stalled).all()):
                break
            # Residual balancing: raise rho when the primal residual dominates.
            ratio = torch.sqrt((r_p / n_p) / (r_d / n_d).clamp(min=1e-14)).clamp(0.1, 10.0)
            change = (~done) & (~stalled) & ((ratio > 3.0) | (ratio < 1 / 3.0))
            if bool(change.any()):
                rho_b = torch.where(change[:, None], (rho_b * ratio[:, None]).clamp(1e-4, 1e4), rho_b)
                Minv, rv = factor(rho_b)
    return ADMMResult(x=x, y=y, iterations=iters, r_prim=r_p, r_dual=r_d, converged=done)


def polish(data: dict, x: np.ndarray, y: np.ndarray, delta: float = 1e-10, refine: int = 3) -> np.ndarray | None:
    """Exact solution on the active set suggested by the ADMM duals.

    Solves  [P  C_A'] [x ]   [-q ]
            [C_A  0 ] [nu] = [b_A]
    with a tiny regularisation and iterative refinement. Returns None if the
    result violates a constraint that was guessed inactive (wrong active set).
    """
    P, q, C, lb, ub = data["P"], data["q"], data["C"], data["lb"], data["ub"]
    z = C @ x
    low = (z - lb < -y) | (ub - lb < 1e-9)
    up = (ub - z < y) & ~low
    act = low | up
    Ca = C[act]
    ba = np.where(low, lb, ub)[act]
    n, ma = P.shape[0], Ca.shape[0]
    Kkt = np.block([[P, Ca.T], [Ca, np.zeros((ma, ma))]])
    reg = Kkt + np.diag(np.concatenate([np.full(n, delta), np.full(ma, -delta)]))
    rhs = np.concatenate([-q, ba])
    try:
        sol = np.linalg.solve(reg, rhs)
        for _ in range(refine):
            sol = sol + np.linalg.solve(reg, rhs - Kkt @ sol)
    except np.linalg.LinAlgError:
        return None
    xp = sol[:n]
    zp = C @ xp
    if not np.all(np.isfinite(xp)) or np.any(zp < lb - 1e-8) or np.any(zp > ub + 1e-8):
        return None
    return xp


@dataclass
class SupportSolution:
    w: np.ndarray | None  # full-length weights, None if no feasible weights were found
    iterations: int
    converged: bool
    polished: bool
    residual: float


def solve_supports(
    inst: Instance,
    supports: list,
    w_start: np.ndarray | None = None,
    do_polish: bool = True,
    max_iter: int = 2000,
    eps: float = 1e-7,
) -> list:
    """Solve the fixed-support QP for several supports of equal size in one batch.

    `w_start` (full-length weights, for example a network's prediction) warm
    starts the iteration; otherwise it starts from equal weights.
    """
    datas = [support_qp_data(inst, s) for s in supports]
    f = lambda key: torch.as_tensor(np.stack([d[key] for d in datas]), dtype=torch.float64)  # noqa: E731
    K = inst.K
    x0 = []
    for d in datas:
        ns, n = d["ns"], d["P"].shape[0]
        w0 = np.full(ns, 1.0 / ns) if w_start is None else np.clip(w_start[d["idx"]], inst.lower[d["idx"]], inst.upper[d["idx"]])
        start = np.zeros(n)
        start[:ns] = K * w0
        if n > ns:
            start[ns:] = K * np.abs(w0 - inst.w_prev[d["idx"]])
        x0.append(start)
    with torch.no_grad():
        res = admm(f("P"), f("q"), f("C"), f("lb"), f("ub"), x0=torch.as_tensor(np.stack(x0)), max_iter=max_iter, eps=eps)
    out = []
    for i, d in enumerate(datas):
        x, y = res.x[i].numpy(), res.y[i].numpy()
        ok = bool(res.converged[i]) or float(res.r_prim[i]) < 1e-5
        polished = False
        if ok and do_polish:
            xp = polish(d, x, y)
            if xp is not None:
                x, polished = xp, True
        w = None
        if ok:
            w = np.zeros(inst.n)
            w[d["idx"]] = x[: d["ns"]] / K
        out.append(SupportSolution(w=w, iterations=int(res.iterations[i]), converged=bool(res.converged[i]),
                                   polished=polished, residual=float(res.r_prim[i])))  # fmt: skip
    return out
