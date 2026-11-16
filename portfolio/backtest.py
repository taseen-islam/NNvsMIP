"""Portfolio returns over time from a panel of daily stock returns.

Timing: weights chosen on date t are traded at the close of t, so the
portfolio return on day t+1 is  r_p = sum_i w_i r_i  with the weights held at
the close of t. Between rebalances the weights drift with prices (buy and
hold); with ``drift=False`` they are reset to the target every day (constant
mix). Any weight not invested (1 - sum w) is cash earning 0.

Stock returns are the panel's `Returns` column: daily total returns of
`Adj Close` (dividends included).
"""

from __future__ import annotations

import datetime as dt
import warnings
from dataclasses import dataclass

import numpy as np
import polars as pl

from .construction import HoldingsLike, as_holdings, daily_rows


@dataclass
class Backtest:
    """Result of `backtest`.

    returns:  Date, Return (net of costs), Gross_Return, Turnover, Cost, Wealth.
              The first row is the initial purchase date: Return = -cost and
              Wealth starts there at 1 - cost.
    weights:  Date, Ticker, Weight: weights held at the close of each date,
              after any rebalance (so they earn the next day's return). Zero
              weights are left out.
    holdings: the target holdings that were passed in, normalised.
    """

    name: str
    returns: pl.DataFrame
    weights: pl.DataFrame
    holdings: pl.DataFrame

    def __repr__(self) -> str:
        r = self.returns
        return (
            f"Backtest({self.name!r}, {r['Date'].min()} to {r['Date'].max()}, "
            f"{r.height} days, final wealth {r['Wealth'][-1]:.4f})"
        )


def backtest(
    panel: pl.DataFrame,
    holdings: HoldingsLike,
    name: str = "portfolio",
    start: dt.date | str | None = None,
    end: dt.date | str | None = None,
    drift: bool = True,
    cost_bps: float = 0.0,
    return_column: str = "Returns",
) -> Backtest:
    """Daily return series of a portfolio.

    Args:
        panel: long Date x Ticker panel like ``panel.parquet`` (needs Date,
            Ticker and `return_column`).
        holdings: a holdings table (Date, Ticker, Weight), a {ticker: weight}
            mapping, or a list of tickers. Missing weights mean equal weight.
            Holdings dated on a non-trading day are applied on the next
            trading day.
        start, end: optional date range of the backtest.
        drift: let weights drift between rebalances (True) or rebalance back to
            the target every day (False).
        cost_bps: proportional trading cost in basis points of traded value
            (turnover = sum |w_new - w_old|), charged on the trade date.
    """
    d = daily_rows(panel).select("Date", "Ticker", return_column)
    if start is not None:
        d = d.filter(pl.col("Date") >= pl.lit(start).cast(pl.Date))
    if end is not None:
        d = d.filter(pl.col("Date") <= pl.lit(end).cast(pl.Date))
    dates = d.get_column("Date").unique().sort()
    if dates.is_empty():
        raise ValueError("No daily rows in the requested date range.")

    h = as_holdings(holdings, start=dates[0])
    tickers = h.get_column("Ticker").unique().sort().to_list()
    unknown = set(tickers) - set(d.get_column("Ticker").unique().to_list())
    if unknown:
        raise ValueError(f"Tickers not in the panel for this range: {sorted(unknown)}")

    # Map each holdings date to the first trading date on or after it.
    cal = pl.DataFrame({"_trade": dates, "_idx": np.arange(len(dates))})
    h_trade = (
        h.sort("Date")
        .join_asof(cal, left_on="Date", right_on="_trade", strategy="forward")
        .drop_nulls("_idx")
    )
    if h_trade.is_empty():
        raise ValueError("All holdings are dated after the last trading date.")
    # If several holdings dates land on the same trading day, keep the latest.
    last = h_trade.group_by("_idx").agg(pl.col("Date").max().alias("_keep"))
    h_trade = h_trade.join(last, on="_idx").filter(pl.col("Date") == pl.col("_keep"))

    col = {t: j for j, t in enumerate(tickers)}
    targets: dict[int, np.ndarray] = {}
    for (idx,), g in h_trade.group_by(["_idx"]):
        w = np.zeros(len(tickers))
        w[[col[t] for t in g["Ticker"]]] = g["Weight"].to_numpy()
        targets[int(idx)] = w

    wide = (
        pl.DataFrame({"Date": dates})
        .join(
            d.filter(pl.col("Ticker").is_in(tickers)).pivot(
                on="Ticker", index="Date", values=return_column
            ),
            on="Date",
            how="left",
        )
        .sort("Date")
    )
    for t in tickers:  # a ticker with no rows in the range
        if t not in wide.columns:
            wide = wide.with_columns(pl.lit(None, dtype=pl.Float64).alias(t))
    R = wide.select(tickers).to_numpy().astype(float)

    first = min(targets)
    T, N = R.shape
    w = np.zeros(N)
    held = np.zeros((T - first, N))
    gross = np.zeros(T - first)
    turnover = np.zeros(T - first)
    current = None
    n_missing = 0
    for k, t in enumerate(range(first, T)):
        if k > 0:
            r = R[t]
            missing = np.isnan(r) & (w != 0)
            n_missing += int(missing.sum())
            r = np.nan_to_num(r, nan=0.0)
            gross[k] = w @ r
            if drift and gross[k] > -1:
                w = w * (1 + r) / (1 + gross[k])
        if t in targets:
            current = targets[t]
        if current is not None and (t in targets or not drift):
            turnover[k] = np.abs(current - w).sum()
            w = current.copy()
        held[k] = w
    if n_missing:
        warnings.warn(
            f"{name}: {n_missing} held stock-days had no return and were treated as 0%.",
            stacklevel=2,
        )

    cost = turnover * cost_bps / 1e4
    net = gross - cost
    out_dates = dates[first:]
    returns = pl.DataFrame(
        {
            "Date": out_dates,
            "Return": net,
            "Gross_Return": gross,
            "Turnover": turnover,
            "Cost": cost,
        }
    ).with_columns(Wealth=(1 + pl.col("Return")).cum_prod())
    weights = (
        pl.DataFrame(held, schema=tickers)
        .with_columns(Date=out_dates)
        .unpivot(index="Date", variable_name="Ticker", value_name="Weight")
        .filter(pl.col("Weight") != 0)
        .sort("Date", "Ticker")
    )
    return Backtest(name=name, returns=returns, weights=weights, holdings=h)
