"""Small validation search for the MLP baseline, so that it is not handicapped
by an arbitrary architecture.

    python -m experiments.tune_mlp

Trains a handful of sizes and weight-decay settings on the 100-asset training
instances and prints the validation loss of each. The best setting is the one
used in `train_models.RUNS["mlp"]`. Results go to results/raw/mlp_tuning.csv.
"""

from __future__ import annotations

import pandas as pd
import torch

from experiments.common import load, raw_dir
from experiments.train_models import _subset
from neural_network.train import TrainConfig, train

GRID = [
    dict(mlp_hidden=512, mlp_depth=3, weight_decay=1e-5, lr=1e-3),  # initial guess
    dict(mlp_hidden=512, mlp_depth=3, weight_decay=1e-1, lr=1e-3),
    dict(mlp_hidden=256, mlp_depth=2, weight_decay=1e-2, lr=1e-3),
    dict(mlp_hidden=256, mlp_depth=2, weight_decay=1e-1, lr=5e-4),
    dict(mlp_hidden=128, mlp_depth=2, weight_decay=1e-2, lr=1e-3),
    dict(mlp_hidden=1024, mlp_depth=2, weight_decay=1e-1, lr=5e-4),
]


def main() -> None:
    torch.set_num_threads(2)
    tr, va = _subset(load("train"), 100), _subset(load("val"), 100)
    rows = []
    for g in GRID:
        cfg = TrainConfig(model="mlp", n_assets=100, epochs=30, **g)
        _, hist = train(cfg, tr, va, verbose=False)
        best = min(hist, key=lambda h: h["bce"] + h["mse"])
        rows.append({**g, "best_epoch": best["epoch"], "val_bce": best["bce"], "val_mse": best["mse"],
                     "val_score": best["bce"] + best["mse"], "recall_at_K": best["support_recall"]})  # fmt: skip
        print(rows[-1], flush=True)
    pd.DataFrame(rows).sort_values("val_score").to_csv(raw_dir() / "mlp_tuning.csv", index=False)


if __name__ == "__main__":
    main()
