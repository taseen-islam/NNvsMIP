"""Supervised training of the networks on CPLEX reference solutions.

Loss (per instance, averaged over assets):

    BCE(logit, target inclusion)  +  beta_w * MSE(K w_pred, K w_ref)  +  constraint term

The inclusion target is the pool marginal of the reference solver by default
(Han et al. [2]: with independent Bernoulli outputs, matching the
energy-weighted solution distribution reduces to cross-entropy against the
marginals), or the single best support with label="optimal".

Constraint term (`constraint=`):
    "none"        plain supervised regression; nothing tells the network that
                  the outputs must be a portfolio
    "penalty"     fixed quadratic penalties on six violation measures
    "lagrangian"  the Lagrangian dual framework of Fioretto et al.: the loss
                  adds  sum_c lambda_c v_c  and after every epoch each
                  multiplier is raised by  dual_lr * (mean violation c)

Violation measures of the raw outputs (p = sigmoid(logit), w):
    budget  |sum w - 1|                      upper  sum relu(w - u)
    neg     sum relu(-w)                     link   sum relu(w - u p)
    band    mean band violation in loading standard deviations
    card    relu(sum p - K) / K
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .features import collate, encode
from .models import BipartiteGNN, MLPBaseline, count_parameters

VIOLATIONS = ("budget", "neg", "upper", "band", "link", "card")


@dataclass
class TrainConfig:
    model: str = "gnn"  # "gnn" or "mlp"
    constraint: str = "none"  # "none", "penalty" or "lagrangian"
    label: str = "marginal"  # "marginal" or "optimal"
    relax_features: bool = False  # feed the continuous-relaxation solution to the network
    hidden: int = 64
    rounds: int = 3
    mlp_hidden: int = 512
    mlp_depth: int = 3
    n_assets: int = 100  # MLP only
    epochs: int = 40
    batch_size: int = 32
    lr: float = 2e-3
    weight_decay: float = 1e-5
    beta_w: float = 1.0
    penalty: float = 10.0
    dual_lr: float = 2.0
    seed: int = 0
    device: str = "auto"


def pick_device(name: str = "auto") -> str:
    """ "auto" means the CPU: for graphs this small it was about six times
    faster per epoch than Apple's MPS backend in our tests."""
    return "cpu" if name == "auto" else name


def build_model(cfg: TrainConfig) -> nn.Module:
    if cfg.model == "gnn":
        return BipartiteGNN(cfg.hidden, cfg.rounds)
    if cfg.model == "mlp":
        return MLPBaseline(cfg.n_assets, cfg.mlp_hidden, cfg.mlp_depth)
    raise ValueError("model must be 'gnn' or 'mlp'.")


def violations(out: dict, batch: dict) -> dict:
    """Per-instance violation measures of the raw outputs, each (B,)."""
    w, p = out["w"], torch.sigmoid(out["logit"])
    aw = torch.einsum("bmn,bn->bm", batch["A"], w)
    band = (torch.relu(batch["lo"] - aw) + torch.relu(aw - batch["hi"])) / batch["band_scale"]
    present = (batch["lo"] > -1e8) | (batch["hi"] < 1e8)
    return {
        "budget": (w.sum(1) - 1).abs(),
        "neg": torch.relu(-w).sum(1),
        "upper": torch.relu(w - batch["upper"]).sum(1),
        "band": (band * present).sum(1) / present.sum(1).clamp(min=1),
        "link": torch.relu(w - batch["upper"] * p).sum(1),
        "card": torch.relu(p.sum(1) - batch["K"]) / batch["K"],
    }


def loss_fn(out: dict, batch: dict, cfg: TrainConfig, multipliers: dict | None = None) -> tuple:
    target = batch["marginal"] if cfg.label == "marginal" else batch["z"]
    bce = nn.functional.binary_cross_entropy_with_logits(out["logit"], target)
    K = batch["K"][:, None]
    mse = ((K * (out["w"] - batch["w"])) ** 2).mean()
    loss = bce + cfg.beta_w * mse
    v = violations(out, batch)
    if cfg.constraint == "penalty":
        loss = loss + cfg.penalty * sum((x**2).mean() for x in v.values())
    elif cfg.constraint == "lagrangian":
        loss = loss + sum(multipliers[k] * x.mean() for k, x in v.items())
    return loss, {"bce": bce.item(), "mse": mse.item(), **{k: x.mean().item() for k, x in v.items()}}


class EncodedSet:
    """Instances encoded once and grouped by universe size (a batch needs one N)."""

    def __init__(self, instances: list, labels: list, n_assets: int | None = None, relax: bool = False):
        self.buckets: dict = {}
        for inst, lab in zip(instances, labels):
            if n_assets is not None and inst.n != n_assets:
                continue
            target = (lab.z.astype(float), lab.marginals if lab.marginals is not None else lab.z.astype(float), lab.w)
            rel = (lab.relax_z, lab.relax_w) if relax and lab.relax_z is not None else None
            self.buckets.setdefault(inst.n, []).append((encode(inst, rel), target))
        self.size = sum(len(v) for v in self.buckets.values())

    def batches(self, batch_size: int, device: str, rng: np.random.Generator | None = None):
        plan = []
        for n, items in self.buckets.items():
            order = rng.permutation(len(items)) if rng is not None else np.arange(len(items))
            plan += [(n, order[i : i + batch_size]) for i in range(0, len(items), batch_size)]
        if rng is not None:
            plan = [plan[i] for i in rng.permutation(len(plan))]
        for n, idx in plan:
            items = [self.buckets[n][i] for i in idx]
            yield collate([e for e, _ in items], [t for _, t in items], device)


@torch.no_grad()
def evaluate(model: nn.Module, data: EncodedSet, cfg: TrainConfig, device: str, multipliers=None) -> dict:
    """Validation loss and how well the top-K scores recover the reference support."""
    model.eval()
    tot, n, hit, held = {}, 0, 0.0, 0.0
    for batch in data.batches(256, device):
        out = model(batch)
        loss, parts = loss_fn(out, batch, cfg, multipliers)
        bs = batch["z"].shape[0]
        for k, v in {"loss": loss.item(), **parts}.items():
            tot[k] = tot.get(k, 0.0) + v * bs
        k_each = batch["K"].long()
        rank = torch.argsort(torch.argsort(out["logit"], dim=1, descending=True), dim=1)
        top = (rank < k_each[:, None]).float()
        hit += (top * batch["z"]).sum().item()
        held += batch["z"].sum().item()
        n += bs
    res = {k: v / max(n, 1) for k, v in tot.items()}
    res["support_recall"] = hit / max(held, 1.0)
    return res


def train(
    cfg: TrainConfig,
    train_set: tuple,
    val_set: tuple,
    init: dict | None = None,
    verbose: bool = True,
) -> tuple:
    """Train a model. `train_set` / `val_set` are (instances, labels).
    Returns (model on CPU, history list). The weights with the best validation
    loss are kept."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = pick_device(cfg.device)
    only = cfg.n_assets if cfg.model == "mlp" else None
    tr = EncodedSet(*train_set, n_assets=only, relax=cfg.relax_features)
    va = EncodedSet(*val_set, n_assets=only, relax=cfg.relax_features)
    model = build_model(cfg).to(device)
    if init is not None:
        model.load_state_dict(init)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = cfg.epochs * sum(-(-len(v) // cfg.batch_size) for v in tr.buckets.values())
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=max(steps, 1), pct_start=0.1)
    mult = {k: 0.0 for k in VIOLATIONS}
    best, best_state, history = float("inf"), None, []
    t0 = time.perf_counter()
    if verbose:
        print(f"  {cfg.model}/{cfg.constraint}: {count_parameters(model):,} parameters, "
              f"{tr.size} training / {va.size} validation instances, device {device}", flush=True)  # fmt: skip
    for epoch in range(cfg.epochs):
        model.train()
        seen, agg = 0, {k: 0.0 for k in VIOLATIONS}
        for batch in tr.batches(cfg.batch_size, device, rng):
            out = model(batch)
            loss, parts = loss_fn(out, batch, cfg, mult)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            bs = batch["z"].shape[0]
            seen += bs
            for k in VIOLATIONS:
                agg[k] += parts[k] * bs
        if cfg.constraint == "lagrangian":  # dual ascent on the mean violations
            for k in VIOLATIONS:
                mult[k] += cfg.dual_lr * agg[k] / seen
        val = evaluate(model, va, cfg, device, mult)
        # Model selection uses the supervised part only, so the three constraint
        # modes are compared at their best predictive fit.
        score = val["bce"] + cfg.beta_w * val["mse"]
        history.append({"epoch": epoch, "seconds": time.perf_counter() - t0, **val, **{f"lambda_{k}": v for k, v in mult.items()}})
        if score < best:
            best, best_state = score, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if verbose and (epoch % 5 == 0 or epoch == cfg.epochs - 1):
            print(f"    epoch {epoch:3d}  val bce {val['bce']:.4f}  mse {val['mse']:.4f}  recall@K {val['support_recall']:.3f}  "
                  f"budget {val['budget']:.3f}  band {val['band']:.3f}  [{time.perf_counter() - t0:.0f}s]", flush=True)  # fmt: skip
    model.load_state_dict(best_state)
    return model.cpu().eval(), history


def save_model(path: str | Path, model: nn.Module, cfg: TrainConfig, history: list) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "config": asdict(cfg), "history": history}, path)


def load_model(path: str | Path) -> tuple:
    """(model in eval mode on CPU, TrainConfig, history)."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    cfg = TrainConfig(**blob["config"])
    model = build_model(cfg)
    model.load_state_dict(blob["state"])
    return model.eval(), cfg, blob["history"]


@torch.no_grad()
def predict(model: nn.Module, inst, encoded: dict | None = None) -> tuple:
    """(inclusion probabilities, raw predicted weights) for one instance, on CPU."""
    batch = collate([encoded if encoded is not None else encode(inst)])
    out = model(batch)
    return torch.sigmoid(out["logit"])[0].numpy().astype(float), out["w"][0].numpy().astype(float)
