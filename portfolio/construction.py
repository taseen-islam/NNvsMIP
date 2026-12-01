"""Build holdings tables: which stocks to hold, with what weight, from when.

A *holdings table* is a polars DataFrame with columns

    Date    the date the weights are chosen (at that day's close)
    Ticker  Yahoo symbol, matching the panel
    Weight  target weight (optional; missing or all-null means equal weight)

Weights chosen on date t are traded at the close of t and earn returns from
t+1 until the next rebalance date. A table without a `Date` column is a static
portfolio bought on the first date of the backtest and held.
"""

from __future__ import annotations

import datetime as dt
from typing import Iterable, Mapping, Union

import polars as pl

HoldingsLike = Union[pl.DataFrame, Mapping[str, float], Iterable[str]]


def daily_rows(panel: pl.DataFrame) -> pl.DataFrame:
    """The panel's daily rows (portfolio returns are computed from daily data)."""
    if "Interval" in panel.columns:
        panel = panel.filter(pl.col("Interval") == "1d")
    return panel


def trading_dates(panel: pl.DataFrame) -> pl.Series:
    """Sorted unique trading dates in the panel."""
    return daily_rows(panel).get_column("Date").unique().sort()


def rebalance_dates(
    panel: pl.DataFrame, every: str = "1mo", when: str = "first"
) -> list[dt.date]:
    """One trading date per period.

    Args:
        every: polars duration of the period: "1d", "1w", "1mo", "3mo", "1y".
        when: "first" or "last" trading day of each period.
    """
    if when not in ("first", "last"):
        raise ValueError("when must be 'first' or 'last'.")
    pick = pl.col("Date").min() if when == "first" else pl.col("Date").max()
    return (
        pl.DataFrame({"Date": trading_dates(panel)})
        .group_by(pl.col("Date").dt.truncate(every).alias("_period"))
        .agg(pick)
        .sort("Date")
        .get_column("Date")
        .to_list()
    )


def as_holdings(holdings: HoldingsLike, start: dt.date | None = None) -> pl.DataFrame:
    """Normalise any accepted holdings input to a (Date, Ticker, Weight) table.

    Accepts a holdings DataFrame, a {ticker: weight} mapping or a list of
    tickers (equal weight). Static inputs (no Date) are dated `start`. On any
    date where every Weight is missing, the holdings are equally weighted.
    """
    if isinstance(holdings, pl.DataFrame):
        h = holdings
    elif isinstance(holdings, Mapping):
        h = pl.DataFrame({"Ticker": list(holdings), "Weight": [float(v) for v in holdings.values()]})
    else:
        h = pl.DataFrame({"Ticker": list(holdings)})
    if "Ticker" not in h.columns:
        raise ValueError("Holdings need a 'Ticker' column.")
    if "Date" not in h.columns:
        if start is None:
            raise ValueError("Static holdings (no 'Date' column) need a start date.")
        h = h.with_columns(pl.lit(start).cast(pl.Date).alias("Date"))
    if "Weight" not in h.columns:
        h = h.with_columns(pl.lit(None, dtype=pl.Float64).alias("Weight"))
    h = h.select(
        pl.col("Date").cast(pl.Date), pl.col("Ticker").cast(pl.String), pl.col("Weight").cast(pl.Float64)
    )

    dupes = h.filter(pl.struct("Date", "Ticker").is_duplicated())
    if dupes.height:
        raise ValueError(f"Duplicate (Date, Ticker) rows in holdings, e.g. {dupes.row(0)}.")
    partial = (
        h.group_by("Date")
        .agg(pl.col("Weight").null_count().alias("nulls"), pl.len().alias("n"))
        .filter((pl.col("nulls") > 0) & (pl.col("nulls") < pl.col("n")))
    )
    if partial.height:
        raise ValueError(
            f"Some but not all weights are missing on {partial['Date'].to_list()[:5]}. "
            "Give every weight on a date, or none (equal weight)."
        )
    return h.with_columns(
        pl.when(pl.col("Weight").is_null().all().over("Date"))
        .then(1.0 / pl.len().over("Date"))
        .otherwise(pl.col("Weight"))
        .alias("Weight")
    ).sort("Date", "Ticker")


def equal_weight(holdings: pl.DataFrame) -> pl.DataFrame:
    """Replace the weights with 1/N per date."""
    return as_holdings(holdings.drop("Weight", strict=False))


def normalize(holdings: pl.DataFrame, total: float = 1.0) -> pl.DataFrame:
    """Scale the weights on each date so they sum to `total`."""
    h = as_holdings(holdings)
    return h.with_columns(pl.col("Weight") * total / pl.col("Weight").sum().over("Date"))


def _members(panel: pl.DataFrame, dates: Iterable[dt.date]) -> pl.DataFrame:
    d = daily_rows(panel).filter(pl.col("Date").is_in(list(dates)))
    return d.filter(pl.col("In_Index")) if "In_Index" in d.columns else d


def index_portfolio(panel: pl.DataFrame, every: str = "3mo") -> pl.DataFrame:
    """The benchmark: panel `Weight` of index members, rescaled to sum to 1.

    The panel's weights change once a quarter, so the default rebalances on the
    first trading day of each quarter and lets weights drift in between, like a
    cap-weighted index. Rescaling is needed because a few members have no Yahoo
    prices, so the members in the panel hold about 95% of the index.
    """
    if "Weight" not in panel.columns:
        raise ValueError("The panel has no 'Weight' column (build it with index_weights).")
    return normalize(
        _members(panel, rebalance_dates(panel, every)).select("Date", "Ticker", "Weight")
    )


def equal_weight_index(panel: pl.DataFrame, every: str = "1mo") -> pl.DataFrame:
    """Every index member (every ticker if there is no `In_Index`) at 1/N."""
    return as_holdings(_members(panel, rebalance_dates(panel, every)).select("Date", "Ticker"))


def top_n(
    panel: pl.DataFrame,
    column: str,
    n: int,
    every: str = "1mo",
    ascending: bool = False,
    weight_column: str | None = None,
    allow_lookahead: bool = False,
) -> pl.DataFrame:
    """Hold the `n` index members with the highest (or lowest) `column` on each
    rebalance date.

    Args:
        weight_column: weight the picks in proportion to this column (e.g.
            "Market_Cap"); equal weight if None.
        allow_lookahead: `fwd_*` columns are realized future returns. Ranking on
            them gives a perfect-foresight portfolio, which is only meaningful as
            an upper bound, so it must be asked for explicitly.
    """
    if column.startswith("fwd_") and not allow_lookahead:
        raise ValueError(
            f"'{column}' uses future data. Pass allow_lookahead=True only for a "
            "perfect-foresight upper bound."
        )
    d = _members(panel, rebalance_dates(panel, every)).drop_nulls(column)
    picks = (
        d.sort(column, descending=not ascending)
        .group_by("Date", maintain_order=True)
        .head(n)
    )
    if weight_column is None:
        return as_holdings(picks.select("Date", "Ticker"))
    return normalize(picks.select("Date", "Ticker", pl.col(weight_column).alias("Weight")))
