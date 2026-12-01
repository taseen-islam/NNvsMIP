"""Generate every dataset and its CPLEX reference labels.

    python -m experiments.make_datasets [--only train,val] [--workers 8] [--force]

Writes data/cache/instances/<name>.pkl, each holding the instances, their
reference labels (optimal weights, support, objective, bound, solution pool)
and labelling statistics.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from experiments.common import (
    MIXED, RESULTS, SYNTHETIC, TRAIN_END, add_relaxations, dataset_path, label_many, save_dataset,
)  # fmt: skip


def synthetic(name: str) -> list:
    from data.synthetic import generate_many

    return generate_many(prefix=name, **SYNTHETIC[name])


def real(name: str) -> list:
    """real_train: four random target draws per date up to TRAIN_END.
    real_test: one draw per later date."""
    from dataclasses import replace
    import datetime as dt

    from data.real_instances import RealMarket
    from data.synthetic import SynthSpec

    market = RealMarket.load()
    end = dt.date.fromisoformat(TRAIN_END)
    train = name == "real_train"
    dates = [d for d in market.dates if (d <= end) == train]
    rng = np.random.default_rng(9_000_000 + train)
    levels, probs = list(MIXED), np.array(list(MIXED.values()))
    out = []
    for d in dates:
        for r in range(4 if train else 1):
            spec = replace(SynthSpec(), level=levels[rng.choice(3, p=probs)])
            out.append(market.instance(d, spec, seed=int(rng.integers(1 << 31)), name=f"{name}-{d.isoformat()}-{r}"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    names = list(SYNTHETIC) + ["real_train", "real_test"]
    if a.only:
        names = [n for n in names if n in a.only.split(",")]
    summary = {}
    for name in names:
        path = dataset_path(name)
        if path.exists() and not a.force:
            added = add_relaxations(name, a.workers)
            print(f"{name}: exists, skipping (use --force to rebuild)" + (f"; added {added} relaxations" if added else ""))
            continue
        instances = synthetic(name) if name in SYNTHETIC else real(name)
        instances, labels, info = label_many(instances, a.workers, desc=name)
        save_dataset(path, instances, labels, info)
        summary[name] = info
    if summary:
        log = RESULTS / "raw" / "datasets.json"
        old = json.loads(log.read_text()) if log.exists() else {}
        log.write_text(json.dumps({**old, **summary}, indent=2))


if __name__ == "__main__":
    main()
