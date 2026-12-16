"""Experiment 5 - realized portfolio performance (and Research Question 6).

    python -m experiments.exp5_backtest [--every 1w] [--cost-bps 5]

Out-of-sample backtest on the Nasdaq-100 from the first rebalance after the
training period (2025-06-30) to the end of the panel. On every rebalance date
each method builds a 25-name tracking portfolio from the same point-in-time
inputs; the portfolios are then held (weights drift) until the next rebalance
and compared with the index.

Two set-ups:
    factor   budget, cardinality, position bounds, factor-exposure bands, alpha floor
    full     + sector bands and a 30% one-way turnover limit against the
             method's own previous portfolio (so the instances differ by method)

Methods: CPLEX; the GNN with the solver-free QP layer (fine-tuned on Nasdaq-100
data, and trained on synthetic data only); the GNN with projection only; the
GNN + trust-region hybrid; the top-K-benchmark heuristic. A method that fails
to return a feasible portfolio on a date keeps its previous holdings.

The optimizer minimises ex-ante tracking error; realized tracking error, active
return and turnover are reported separately because a better optimum need not
give a better realized outcome.

Outputs: results/raw/backtest_dates.csv    one row per date x method (ex-ante)
         results/raw/backtest_holdings.csv target weights of every method on every date
         results/raw/backtest_summary.csv  realized statistics per method
         results/raw/backtest_returns.csv  daily returns per method
"""

from __future__ import annotations

import argparse
import datetime as dt
import time

import numpy as np
import pandas as pd
import polars as pl
import torch

from data.real_instances import PANEL, RealMarket, backtest_spec
from experiments.common import TRAIN_END, Predictor, add_solver_arg, raw_dir, use_solver
from hybrid.methods import SUBMIP, bench_topk, predict_and_search
from mip.solver import solve_mip
from mip.formulation import check, objective
from neural_network.decode import decode_project, decode_qp, decode_sample
from portfolio import backtest, index_portfolio, rebalance_dates, summary
from stats.metrics import FEAS_TOL


def make_methods(gnn_real: Predictor, gnn_syn: Predictor) -> dict:
    def nn_layer(pred):
        def run(inst):
            p, w, t_nn = pred(inst)
            t0 = time.perf_counter()
            d = decode_qp(inst, p, w)
            if not d.found:  # top-K support infeasible: fall back to sampled supports
                d = decode_sample(inst, p, w, n_samples=32)
            return d.w, t_nn + time.perf_counter() - t0
        return run

    def nn_project(inst):
        p, w, t_nn = gnn_real(inst)
        t0 = time.perf_counter()
        return decode_project(inst, p, w).w, t_nn + time.perf_counter() - t0

    def hybrid(inst):
        p, _, t_nn = gnn_real(inst)
        out = predict_and_search(inst, p, 0.9, 0.5, 2)
        return out.w, t_nn + out.runtime

    def cplex(inst):
        res = solve_mip(inst, SUBMIP)
        return res.w, res.runtime

    def heuristic(inst):
        out = bench_topk(inst)
        return out.w, out.runtime

    return {
        "CPLEX (MIP)": cplex,
        "GNN + trust-region search (hybrid)": hybrid,
        "GNN + QP layer (NN only)": nn_layer(gnn_real),
        "GNN synthetic-only + QP layer (NN only)": nn_layer(gnn_syn),
        "GNN + projection (NN only)": nn_project,
        "Top-K benchmark + QP (heuristic)": heuristic,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    add_solver_arg(ap)
    ap.add_argument("--every", default="1w")
    ap.add_argument("--cost-bps", type=float, default=5.0)
    a = ap.parse_args()
    use_solver(a)
    torch.set_num_threads(1)
    panel = pl.read_parquet(PANEL)
    market = RealMarket.load()
    start = dt.date.fromisoformat(TRAIN_END)
    last = market.dates[-1]
    dates = [d for d in rebalance_dates(panel, every=a.every, when="last") if start < d < last - dt.timedelta(days=4)]
    print(f"{len(dates)} rebalance dates, {dates[0]} to {dates[-1]}", flush=True)
    methods = make_methods(Predictor("gnn_real"), Predictor("gnn"))

    date_rows, books = [], {}
    for level in ("factor", "full"):
        spec = backtest_spec(level)
        cplex_obj = {}
        for name, fn in methods.items():
            prev, holdings = None, []
            for d in dates:
                # The first date has no previous portfolio, so it uses the factor-level instance.
                lvl = level if (level == "factor" or prev is not None) else "factor"
                inst = market.instance(d, backtest_spec(lvl), seed=0, w_prev=prev)
                w, seconds = fn(inst)
                ok = w is not None and check(inst, w, tol=FEAS_TOL)["feasible"]
                row = {"setup": level, "method": name, "date": d.isoformat(), "seconds": seconds,
                       "returned": w is not None, "feasible": bool(ok), "n": inst.n, "K": inst.K}  # fmt: skip
                if w is not None:
                    ck = check(inst, w, tol=FEAS_TOL)
                    row |= {"te_ex_ante": float(np.sqrt(objective(inst, w))), "n_held": ck["n_held"],
                            "max_violation": ck["max_violation"], "band_violation": ck["band"]}  # fmt: skip
                    if prev is not None:
                        row["turnover"] = 0.5 * float(sum(abs(w[i] - prev.get(t, 0.0)) for i, t in enumerate(inst.meta["tickers"]))
                                                      + sum(v for t, v in prev.items() if t not in inst.meta["tickers"]))  # fmt: skip
                    if level == "factor":  # identical instances across methods: gaps are comparable
                        if name == "CPLEX (MIP)":
                            cplex_obj[d] = objective(inst, w)
                        row["gap_to_cplex"] = (objective(inst, w) - cplex_obj[d]) / cplex_obj[d]
                    # A portfolio that is returned is traded even if it misses a band (projection does).
                    prev = {t: float(x) for t, x in zip(inst.meta["tickers"], w) if x > 1e-7}
                    row["kept_previous"] = False
                else:
                    row["kept_previous"] = True
                if prev is not None:
                    holdings += [{"Date": d, "Ticker": t, "Weight": x} for t, x in prev.items()]
                date_rows.append(row)
            books[(level, name)] = pl.DataFrame(holdings, schema={"Date": pl.Date, "Ticker": pl.String, "Weight": pl.Float64})
            print(f"  {level:6s} {name}: done", flush=True)
    pd.DataFrame(date_rows).to_csv(raw_dir() / "backtest_dates.csv", index=False)

    # Keep the holdings, so the realized statistics can be recomputed without re-optimising.
    pl.concat([h.with_columns(setup=pl.lit(level), method=pl.lit(name)) for (level, name), h in books.items()]).write_csv(
        raw_dir() / "backtest_holdings.csv")
    summarise(panel, books, dates[0], a.cost_bps)


def summarise(panel: pl.DataFrame, books: dict, start, cost_bps: float) -> None:
    """Realized statistics of every book against the index."""
    import warnings

    as_frame = lambda x: pd.DataFrame(x.to_dicts())  # noqa: E731  (avoids the pyarrow dependency of to_pandas)
    bench = backtest(panel, index_portfolio(panel), name="Nasdaq-100 (benchmark)", start=start)
    summaries, returns = [], [bench.returns.select("Date", pl.col("Return").alias("Nasdaq-100 (benchmark)"))]
    for (level, name), h in books.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bt = backtest(panel, h, name=name, start=start, cost_bps=cost_bps)
            gross = backtest(panel, h, name=name, start=start, cost_bps=0.0)
        s = as_frame(summary([bt], benchmark=bench))
        s.insert(0, "setup", level)
        g = summary([gross], benchmark=bench)
        s["Tracking_Error_gross"] = g["Tracking_Error"][0]
        s["Active_Return_gross"] = g["Active_Return"][0]
        summaries.append(s)
        returns.append(bt.returns.select("Date", pl.col("Return").alias(f"{level}|{name}")))
    b = as_frame(summary([bench]))
    b.insert(0, "setup", "benchmark")
    pd.concat(summaries + [b]).to_csv(raw_dir() / "backtest_summary.csv", index=False)
    wide = returns[0]
    for r in returns[1:]:
        wide = wide.join(r, on="Date", how="left")
    wide.sort("Date").write_csv(raw_dir() / "backtest_returns.csv")
    print(pd.concat(summaries)[["setup", "Portfolio", "Ann_Return", "Tracking_Error", "Active_Return", "Info_Ratio", "Ann_Turnover"]].to_string(index=False))


if __name__ == "__main__":
    main()
