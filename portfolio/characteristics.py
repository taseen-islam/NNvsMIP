"""What a portfolio holds over time: factor exposures, liquidity, sectors,
concentration.

Each function combines a backtest's daily weights (held at the close of each
date) with the panel's stock characteristics on the same date. The panel's
features are point-in-time, so these are the exposures you could have
measured on that day.
"""

from __future__ import annotations

from typing import Sequence, Union

import polars as pl

from .backtest import Backtest
from .construction import daily_rows

WeightsLike = Union[Backtest, pl.DataFrame]

FACTOR_BETAS = ("Beta_Mkt-RF", "Beta_SMB", "Beta_HML", "Beta_RMW", "Beta_CMA", "Beta_Mom")


def weights_frame(x: WeightsLike) -> pl.DataFrame:
    """(Date, Ticker, Weight) of a Backtest or a weights table."""
    w = x.weights if isinstance(x, Backtest) else x
    return w.select("Date", "Ticker", "Weight")


def _with_panel(x: WeightsLike, panel: pl.DataFrame, columns: Sequence[str]) -> pl.DataFrame:
    missing = [c for c in columns if c not in panel.columns]
    if missing:
        raise ValueError(f"Columns not in the panel: {missing}")
    return weights_frame(x).join(
        daily_rows(panel).select("Date", "Ticker", *columns), on=["Date", "Ticker"], how="left"
    )


def exposures(
    x: WeightsLike,
    panel: pl.DataFrame,
    columns: Sequence[str],
    normalize: bool = True,
) -> pl.DataFrame:
    """Date + the portfolio's weighted value of each column.

    normalize=True: weighted average over holdings that have a value
        (sum w x / sum w), e.g. average `Momentum_z` or `adv_dollar_20d`.
    normalize=False: plain sum w x, which is the right aggregation for betas
        (the portfolio's beta, counting cash as beta 0).
    """
    j = _with_panel(x, panel, columns)
    aggs = []
    for c in columns:
        wx = (pl.col("Weight") * pl.col(c)).sum()
        if normalize:
            wx = wx / pl.col("Weight").filter(pl.col(c).is_not_null()).sum()
        aggs.append(wx.alias(c))
    return j.group_by("Date").agg(aggs).sort("Date")


def factor_exposures(
    x: WeightsLike, panel: pl.DataFrame, columns: Sequence[str] = FACTOR_BETAS
) -> pl.DataFrame:
    """Portfolio Fama-French betas (sum w beta) over time. The panel's betas are
    lagged by the factor publication delay, so they are point-in-time."""
    return exposures(x, panel, columns, normalize=False)


def liquidity(
    x: WeightsLike,
    panel: pl.DataFrame,
    capital: float = 1e8,
    participation: float = 0.10,
) -> pl.DataFrame:
    """Liquidity of the holdings over time.

    Columns:
        ADV_Dollar         weighted average 20-day average dollar volume (USD)
        Amihud             weighted average Amihud illiquidity (price impact per $1M)
        Spread             weighted average Corwin-Schultz spread estimate
        Days_To_Liquidate  days to sell the least liquid position, trading at
                           most `participation` of its daily dollar volume, for a
                           portfolio worth `capital` USD
        Pct_1_Day          fraction of the portfolio that can be sold in one day
    """
    cols = ["adv_dollar_20d", "amihud_illiq_60d", "hl_spread_20d"]
    avg = exposures(x, panel, cols).rename(
        {"adv_dollar_20d": "ADV_Dollar", "amihud_illiq_60d": "Amihud", "hl_spread_20d": "Spread"}
    )
    days = pl.col("Weight").abs() * capital / (participation * pl.col("adv_dollar_20d"))
    cap = participation * pl.col("adv_dollar_20d") / capital
    trade = (
        _with_panel(x, panel, ["adv_dollar_20d"])
        .group_by("Date")
        .agg(
            Days_To_Liquidate=days.max(),
            Pct_1_Day=pl.min_horizontal(pl.col("Weight").abs(), cap).sum()
            / pl.col("Weight").abs().sum(),
        )
    )
    return avg.join(trade, on="Date").sort("Date")


def sector_weights(x: WeightsLike, panel: pl.DataFrame, column: str = "sector") -> pl.DataFrame:
    """Date, sector, Weight: total weight per sector (unknown sector = 'Unknown')."""
    return (
        _with_panel(x, panel, [column])
        .with_columns(pl.col(column).fill_null("Unknown"))
        .group_by("Date", column)
        .agg(pl.col("Weight").sum())
        .sort("Date", column)
    )


def concentration(x: WeightsLike) -> pl.DataFrame:
    """Date, N_Holdings, Effective_N (1 / sum w^2 of the invested weights),
    Max_Weight, Gross (sum |w|), Net (sum w; 1 - Net is cash)."""
    return (
        weights_frame(x)
        .group_by("Date")
        .agg(
            N_Holdings=pl.len(),
            Effective_N=pl.col("Weight").abs().sum() ** 2 / (pl.col("Weight") ** 2).sum(),
            Max_Weight=pl.col("Weight").max(),
            Gross=pl.col("Weight").abs().sum(),
            Net=pl.col("Weight").sum(),
        )
        .sort("Date")
    )


def active_weights(x: WeightsLike, benchmark: WeightsLike) -> pl.DataFrame:
    """Date, Ticker, Weight, Benchmark, Active (= Weight - Benchmark)."""
    a = weights_frame(x)
    b = weights_frame(benchmark).rename({"Weight": "Benchmark"})
    return (
        a.join(b, on=["Date", "Ticker"], how="full", coalesce=True)
        .filter(pl.col("Date").is_in(a["Date"].unique().to_list()))
        .with_columns(pl.col("Weight", "Benchmark").fill_null(0.0))
        .with_columns(Active=pl.col("Weight") - pl.col("Benchmark"))
        .sort("Date", "Ticker")
    )
