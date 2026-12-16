"""Train every network used in the paper.

    python -m experiments.train_models [--only gnn,mlp] [--epochs 40] [--force] [--solver scip]

    mlp             feed-forward baseline, 100-asset instances only
    gnn             bipartite GNN, plain supervised loss            (main model)
    gnn_n100        the same GNN trained on the MLP's data (100-asset instances only)
    gnn_penalty     + fixed quadratic constraint penalties          (soft constraint-aware)
    gnn_lagrangian  + learned Lagrange multipliers                  (soft constraint-aware)
    gnn_optlabel    trained on the single best support instead of pool marginals
    gnn_relax       GNN that also reads the continuous-relaxation solution (one
                    convex solve per instance at inference)
    gnn_real        `gnn` fine-tuned on Nasdaq-100 instances up to 2025-06-30

Models are saved to results/models/<name>.pt with their training history.
With --solver scip they are trained on the SCIP-labelled datasets (where they
exist) and saved to results/models_scip/.
"""

from __future__ import annotations

import argparse
import time

import pandas as pd

from experiments.common import add_solver_arg, load, model_path, models_dir, raw_dir, use_solver
from neural_network.train import TrainConfig, load_model, save_model, train

RUNS = {
    # A search over width, depth and weight decay (experiments/tune_mlp.py) moved the
    # validation loss by under 2%, so the first setting tried is kept.
    "mlp": dict(cfg=dict(model="mlp", n_assets=100, lr=1e-3, epochs=60), data="train", only_n=100),
    "gnn": dict(cfg=dict(model="gnn"), data="train"),
    "gnn_n100": dict(cfg=dict(model="gnn"), data="train", only_n=100),
    "gnn_penalty": dict(cfg=dict(model="gnn", constraint="penalty"), data="train"),
    "gnn_lagrangian": dict(cfg=dict(model="gnn", constraint="lagrangian"), data="train"),
    "gnn_optlabel": dict(cfg=dict(model="gnn", label="optimal"), data="train"),
    "gnn_relax": dict(cfg=dict(model="gnn", relax_features=True), data="train"),
    "gnn_real": dict(cfg=dict(model="gnn", epochs=20, lr=5e-4), data="real_train", init="gnn"),
}


def _subset(data: tuple, n: int | None) -> tuple:
    if n is None:
        return data
    keep = [i for i, inst in enumerate(data[0]) if inst.n == n]
    return [data[0][i] for i in keep], [data[1][i] for i in keep]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--threads", type=int, default=0, help="torch threads (0 = library default)")
    add_solver_arg(ap)
    a = ap.parse_args()
    use_solver(a)
    if a.threads:
        import torch

        torch.set_num_threads(a.threads)
    names = [n for n in RUNS if not a.only or n in a.only.split(",")]
    rows = []
    for name in names:
        path = models_dir() / f"{name}.pt"
        if path.exists() and not a.force:
            print(f"{name}: exists, skipping (use --force to retrain)")
            continue
        run = RUNS[name]
        cfg = TrainConfig(**run["cfg"])
        if a.epochs:
            cfg.epochs = a.epochs
        print(f"{name}: training", flush=True)
        if run["data"] == "real_train":
            # Chronological split inside the training period: the last 40 dates validate.
            inst, lab = load("real_train")
            dates = sorted({i.meta["date"] for i in inst})
            cut = dates[-40]
            tr = [k for k, i in enumerate(inst) if i.meta["date"] < cut]
            va = [k for k, i in enumerate(inst) if i.meta["date"] >= cut]
            train_set = ([inst[k] for k in tr], [lab[k] for k in tr])
            val_set = ([inst[k] for k in va], [lab[k] for k in va])
        else:
            train_set = _subset(load(run["data"]), run.get("only_n"))
            val_set = _subset(load("val"), run.get("only_n"))
        init = load_model(model_path(run["init"]))[0].state_dict() if "init" in run else None
        t0 = time.perf_counter()
        model, history = train(cfg, train_set, val_set, init=init)
        save_model(path, model, cfg, history)
        best = min(history, key=lambda h: h["bce"] + cfg.beta_w * h["mse"])
        rows.append({"model": name, "train_instances": len(train_set[0]), "seconds": time.perf_counter() - t0,
                     "best_epoch": best["epoch"], **{k: best[k] for k in ("bce", "mse", "support_recall", "budget", "band")}})  # fmt: skip
        pd.DataFrame(history).assign(model=name).to_csv(raw_dir() / f"training_{name}.csv", index=False)
    for row in rows:  # one file per model, so parallel training runs never overwrite each other
        pd.DataFrame([row]).to_csv(raw_dir() / f"training_summary_{row['model']}.csv", index=False)
    if rows:
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
