"""Realized performance and risk of portfolio return series.

Every function takes a `Backtest` or a DataFrame with `Date` and `Return`
(daily simple returns). Relative measures (correlation, beta, tracking error,
information ratio) compare two series on the dates they share. Annualisation
uses 252 trading days. `rf` is an annual risk-free rate as a decimal.
"""

from __future__ import annotations

from typing import Sequence, Union

import numpy as np
import polars as pl

from .backtest import Backtest

TRADING_DAYS = 252
SeriesLike = Union[Backtest, pl.DataFrame]


def returns_frame(x: SeriesLike) -> pl.DataFrame:
    """(Date, Return) of a Backtest or a returns DataFrame, sorted by date."""
    df = x.returns if isinstance(x, Backtest) else x
    if not {"Date", "Return"} <= set(df.columns):
        raise ValueError("Expected a Backtest or a DataFrame with 'Date' and 'Return'.")
    return df.select("Date", "Return").drop_nulls().sort("Date")


def name_of(x: SeriesLike, default: str = "portfolio") -> str:
    return x.name if isinstance(x, Backtest) else default


def _r(x: SeriesLike) -> np.ndarray:
    return returns_frame(x)["Return"].to_numpy()


def _aligned(a: SeriesLike, b: SeriesLike) -> tuple[np.ndarray, np.ndarray]:
    j = returns_frame(a).join(returns_frame(b), on="Date", suffix="_b")
    if j.height < 2:
        raise ValueError("The two series share fewer than 2 dates.")
    return j["Return"].to_numpy(), j["Return_b"].to_numpy()


def _daily_rf(rf: float) -> float:
    return (1 + rf) ** (1 / TRADING_DAYS) - 1


# ---- absolute measures -------------------------------------------------- #
def total_return(x: SeriesLike) -> float:
    return float(np.prod(1 + _r(x)) - 1)


def annualized_return(x: SeriesLike) -> float:
    """Geometric (compound) annual growth rate."""
    r = _r(x)
    return float(np.prod(1 + r) ** (TRADING_DAYS / len(r)) - 1)


def annualized_volatility(x: SeriesLike) -> float:
    return float(np.std(_r(x), ddof=1) * np.sqrt(TRADING_DAYS))


def downside_volatility(x: SeriesLike, rf: float = 0.0) -> float:
    """Annualised semi-deviation below the risk-free rate."""
    ex = _r(x) - _daily_rf(rf)
    return float(np.sqrt(np.mean(np.minimum(ex, 0) ** 2)) * np.sqrt(TRADING_DAYS))


def sharpe_ratio(x: SeriesLike, rf: float = 0.0) -> float:
    """Annualised mean excess return over annualised volatility."""
    ex = _r(x) - _daily_rf(rf)
    sd = np.std(ex, ddof=1)
    return float(np.mean(ex) / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else float("nan")


def sortino_ratio(x: SeriesLike, rf: float = 0.0) -> float:
    ex = _r(x) - _daily_rf(rf)
    dd = np.sqrt(np.mean(np.minimum(ex, 0) ** 2))
    return float(np.mean(ex) / dd * np.sqrt(TRADING_DAYS)) if dd > 0 else float("nan")


def drawdowns(x: SeriesLike) -> pl.DataFrame:
    """Date, Drawdown: wealth relative to its running peak, minus 1 (<= 0)."""
    w = returns_frame(x).with_columns(Wealth=(1 + pl.col("Return")).cum_prod())
    peak = pl.max_horizontal(pl.col("Wealth").cum_max(), pl.lit(1.0))
    return w.select("Date", Drawdown=pl.col("Wealth") / peak - 1)


def max_drawdown(x: SeriesLike) -> float:
    return float(drawdowns(x)["Drawdown"].min())


def calmar_ratio(x: SeriesLike) -> float:
    mdd = max_drawdown(x)
    return annualized_return(x) / abs(mdd) if mdd < 0 else float("nan")


def value_at_risk(x: SeriesLike, level: float = 0.95) -> float:
    """Historical 1-day VaR as a positive loss (0.02 = 2%)."""
    return float(-np.quantile(_r(x), 1 - level))


def expected_shortfall(x: SeriesLike, level: float = 0.95) -> float:
    """Mean loss on the days beyond the VaR (CVaR), as a positive number."""
    r = _r(x)
    return float(-r[r <= np.quantile(r, 1 - level)].mean())


def hit_rate(x: SeriesLike) -> float:
    """Fraction of days with a positive return."""
    return float(np.mean(_r(x) > 0))


def average_turnover(x: Backtest, annualize: bool = True) -> float:
    """Mean one-way turnover per year (or per day), excluding the initial purchase."""
    t = x.returns["Turnover"].to_numpy()[1:]
    if len(t) == 0:
        return 0.0
    return float(t.mean() * (TRADING_DAYS if annualize else 1) / 2)


# ---- relative measures -------------------------------------------------- #
def correlation(a: SeriesLike, b: SeriesLike) -> float:
    ra, rb = _aligned(a, b)
    return float(np.corrcoef(ra, rb)[0, 1])


def beta(a: SeriesLike, b: SeriesLike) -> float:
    """Sensitivity of `a` to `b`: cov(a, b) / var(b)."""
    ra, rb = _aligned(a, b)
    return float(np.cov(ra, rb)[0, 1] / np.var(rb, ddof=1))


def tracking_error(a: SeriesLike, b: SeriesLike) -> float:
    """Annualised standard deviation of the daily return difference a - b."""
    ra, rb = _aligned(a, b)
    return float(np.std(ra - rb, ddof=1) * np.sqrt(TRADING_DAYS))


def active_return(a: SeriesLike, b: SeriesLike) -> float:
    """Annualised mean of the daily return difference a - b (arithmetic)."""
    ra, rb = _aligned(a, b)
    return float(np.mean(ra - rb) * TRADING_DAYS)


def information_ratio(a: SeriesLike, b: SeriesLike) -> float:
    te = tracking_error(a, b)
    return active_return(a, b) / te if te > 0 else float("nan")


# ---- tables ------------------------------------------------------------- #
def summary(
    portfolios: Sequence[SeriesLike] | SeriesLike,
    benchmark: SeriesLike | None = None,
    rf: float = 0.0,
) -> pl.DataFrame:
    """One row of performance and risk statistics per portfolio."""
    if isinstance(portfolios, (Backtest, pl.DataFrame)):
        portfolios = [portfolios]
    rows = []
    for i, p in enumerate(portfolios):
        row = {
            "Portfolio": name_of(p, f"portfolio_{i}"),
            "Start": returns_frame(p)["Date"].min(),
            "End": returns_frame(p)["Date"].max(),
            "Total_Return": total_return(p),
            "Ann_Return": annualized_return(p),
            "Ann_Volatility": annualized_volatility(p),
            "Downside_Vol": downside_volatility(p, rf),
            "Sharpe": sharpe_ratio(p, rf),
            "Sortino": sortino_ratio(p, rf),
            "Max_Drawdown": max_drawdown(p),
            "Calmar": calmar_ratio(p),
            "VaR_95": value_at_risk(p),
            "CVaR_95": expected_shortfall(p),
            "Hit_Rate": hit_rate(p),
            "Ann_Turnover": average_turnover(p) if isinstance(p, Backtest) else None,
        }
        if benchmark is not None:
            row |= {
                "Correlation": correlation(p, benchmark),
                "Beta": beta(p, benchmark),
                "Tracking_Error": tracking_error(p, benchmark),
                "Active_Return": active_return(p, benchmark),
                "Info_Ratio": information_ratio(p, benchmark),
            }
        rows.append(row)
    return pl.DataFrame(rows)


def returns_wide(portfolios: Sequence[SeriesLike]) -> pl.DataFrame:
    """Date x portfolio table of daily returns on the dates all series share."""
    out = None
    for i, p in enumerate(portfolios):
        f = returns_frame(p).rename({"Return": name_of(p, f"portfolio_{i}")})
        out = f if out is None else out.join(f, on="Date")
    return out.sort("Date")


def correlation_matrix(portfolios: Sequence[SeriesLike]) -> pl.DataFrame:
    """Pairwise correlation of daily returns (shared dates only)."""
    wide = returns_wide(portfolios)
    names = [c for c in wide.columns if c != "Date"]
    C = np.corrcoef(wide.select(names).to_numpy(), rowvar=False)
    return pl.DataFrame(C, schema=names).insert_column(0, pl.Series("Portfolio", names))


def period_returns(x: SeriesLike, every: str = "1mo") -> pl.DataFrame:
    """Compounded return per calendar period (Period = start of the period)."""
    return (
        returns_frame(x)
        .group_by(pl.col("Date").dt.truncate(every).alias("Period"))
        .agg(Return=(1 + pl.col("Return")).product() - 1)
        .sort("Period")
    )


# ---- rolling measures --------------------------------------------------- #
def rolling_metrics(x: SeriesLike, window: int = 63, rf: float = 0.0) -> pl.DataFrame:
    """Date, Return (annualised mean), Volatility, Sharpe over a trailing window."""
    rfd = _daily_rf(rf)
    ex = pl.col("Return") - rfd
    s = TRADING_DAYS**0.5
    return returns_frame(x).select(
        "Date",
        Return=pl.col("Return").rolling_mean(window) * TRADING_DAYS,
        Volatility=pl.col("Return").rolling_std(window) * s,
        Sharpe=ex.rolling_mean(window) / ex.rolling_std(window) * s,
    )


def rolling_relative(a: SeriesLike, b: SeriesLike, window: int = 63) -> pl.DataFrame:
    """Date, Correlation, Beta, Tracking_Error, Active_Return of `a` versus `b`."""
    j = returns_frame(a).join(returns_frame(b), on="Date", suffix="_b").sort("Date")
    ra, rb = pl.col("Return"), pl.col("Return_b")
    diff = ra - rb
    return j.select(
        "Date",
        Correlation=pl.rolling_corr(ra, rb, window_size=window),
        Beta=pl.rolling_cov(ra, rb, window_size=window) / rb.rolling_var(window),
        Tracking_Error=diff.rolling_std(window) * TRADING_DAYS**0.5,
        Active_Return=diff.rolling_mean(window) * TRADING_DAYS,
    )
