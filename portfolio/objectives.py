"""Ex-ante (forward-looking) portfolio measures for the optimizers.

These are the objective and constraint terms the CPLEX MIQP and the GNN will
optimize. `asset_inputs` builds the vectors and matrices for one rebalance
date using only data available on that date; the functions below evaluate a
weight vector `w` (aligned with `AssetInputs.tickers`) against them:

    maximize  expected_return, sharpe_ratio, liquidity (weighted_average of
              adv_dollar), a target factor_exposures profile
    minimize  volatility, tracking_error / correlation with other portfolios,
              days_to_liquidate, turnover

All measures are annualised (covariance x 252) and use decimals.
"""

from __future__ import annotations

import datetime as dt
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from dataloader import (  # noqa: E402
    TRADING_DAYS,
    factor_covariance,
    returns_matrix,
    shrunk_covariance,
)

from .characteristics import FACTOR_BETAS  # noqa: E402
from .construction import daily_rows  # noqa: E402


@dataclass
class AssetInputs:
    """Optimizer inputs for one date, all aligned with `tickers`.

    mu         expected annual returns (or scores, if built from a score column)
    cov        annualised covariance matrix (N x N)
    betas      Fama-French betas (N x K), columns `factor_names`; 0 if unknown
    adv_dollar 20-day average dollar volume (USD); NaN if unknown
    amihud     Amihud illiquidity; NaN if unknown
    sector     sector label per ticker
    benchmark  index weights rescaled to sum to 1 over `tickers` (zeros if the
               panel has no Weight column)
    """

    date: dt.date
    tickers: list[str]
    mu: np.ndarray
    cov: np.ndarray
    betas: np.ndarray
    factor_names: list[str]
    adv_dollar: np.ndarray
    amihud: np.ndarray
    sector: list[str]
    benchmark: np.ndarray
    info: dict = field(default_factory=dict)

    def to_holdings(self, w: np.ndarray, min_weight: float = 0.0) -> pl.DataFrame:
        """A (Date, Ticker, Weight) holdings table for `backtest`."""
        w = np.asarray(w, dtype=float)
        keep = np.abs(w) > min_weight
        return pl.DataFrame(
            {
                "Date": [self.date] * int(keep.sum()),
                "Ticker": [t for t, k in zip(self.tickers, keep) if k],
                "Weight": w[keep],
            },
            schema={"Date": pl.Date, "Ticker": pl.String, "Weight": pl.Float64},
        )

    def align(self, weights: pl.DataFrame | Mapping[str, float]) -> np.ndarray:
        """Weight vector in `tickers` order from a table or {ticker: weight}."""
        if isinstance(weights, pl.DataFrame):
            weights = dict(zip(weights["Ticker"], weights["Weight"]))
        return np.array([float(weights.get(t, 0.0)) for t in self.tickers])


def asset_inputs(
    panel: pl.DataFrame,
    date: dt.date | str,
    tickers: Sequence[str] | None = None,
    mu: str = "historical",
    cov: str = "shrunk",
    lookback: int = TRADING_DAYS,
    factor_lag_days: int = 90,
) -> AssetInputs:
    """Build the optimizer inputs as of the close of `date` (point-in-time).

    Args:
        date: rebalance date; the last trading date on or before it is used.
        tickers: universe; default = index members on that date (all tickers if
            the panel has no In_Index). Tickers without a complete return
            history over the lookback window are dropped (they have no
            covariance estimate) and listed in `info["dropped"]`.
        mu: "historical" (mean daily return over the lookback, x 252) or the
            name of a panel column read on `date`, e.g. a model forecast or
            "alpha_score" (a z-score, so it ranks stocks but is not a return).
            `fwd_*` columns are refused: they are realized future returns.
        cov: "shrunk" (Ledoit-Wolf), "sample", or "factor" (B Sigma_f B' + D).
    """
    if mu.startswith("fwd_"):
        raise ValueError(f"mu='{mu}' is a realized future return (look-ahead).")
    d = daily_rows(panel)
    date = d.filter(pl.col("Date") <= pl.lit(date).cast(pl.Date))["Date"].max()
    if date is None:
        raise ValueError("No trading dates on or before the requested date.")
    today = d.filter(pl.col("Date") == date)
    if tickers is None:
        members = today.filter(pl.col("In_Index")) if "In_Index" in today.columns else today
        tickers = members["Ticker"].to_list()
    tickers = sorted(set(tickers))

    hist_tickers, R = returns_matrix(d.filter(pl.col("Ticker").is_in(tickers)), str(date), lookback)
    keep = [t for t in tickers if t in hist_tickers]
    dropped = sorted(set(tickers) - set(keep))
    if dropped:
        warnings.warn(f"{date}: dropped {dropped} (incomplete {lookback}-day history).", stacklevel=2)
    R = R[:, [hist_tickers.index(t) for t in keep]]

    info: dict = {"dropped": dropped, "lookback": R.shape[0]}
    # numpy 2.0 with Apple's Accelerate BLAS raises spurious floating-point
    # warnings in matmul; check the result is finite instead.
    with np.errstate(all="ignore"):
        if cov == "shrunk":
            Sigma, info["shrinkage"] = shrunk_covariance(R)
        elif cov == "sample":
            Sigma = np.cov(R, rowvar=False) * TRADING_DAYS
        elif cov == "factor":
            Sigma = factor_covariance(d, keep, str(date), lookback, factor_lag_days)
        else:
            raise ValueError("cov must be 'shrunk', 'sample' or 'factor'.")
    if not np.all(np.isfinite(Sigma)):
        raise ValueError(f"{date}: the {cov} covariance matrix has non-finite entries.")

    order = pl.DataFrame({"Ticker": keep})
    row = order.join(today, on="Ticker", how="left", maintain_order="left")

    def vec(col: str, fill: float = np.nan) -> np.ndarray:
        if col not in row.columns:
            return np.full(len(keep), fill)
        return row[col].cast(pl.Float64).fill_null(fill).to_numpy()

    if mu == "historical":
        mu_vec = R.mean(axis=0) * TRADING_DAYS
    elif mu in row.columns:
        mu_vec = vec(mu, 0.0)
    else:
        raise ValueError(f"mu must be 'historical' or a panel column, got '{mu}'.")

    # Latest non-null betas on or before the date (the panel already lags them).
    factor_names = [c for c in FACTOR_BETAS if c in d.columns]
    betas = (
        order.join(
            d.filter(pl.col("Date") <= date, pl.col("Ticker").is_in(keep))
            .drop_nulls(subset=factor_names)
            .sort("Date")
            .group_by("Ticker")
            .last()
            .select("Ticker", *factor_names),
            on="Ticker",
            how="left",
            maintain_order="left",
        )
        .select(factor_names)
        .fill_null(0.0)
        .to_numpy()
    )

    bench = vec("Weight", 0.0) if "Weight" in row.columns else np.zeros(len(keep))
    if "In_Index" in row.columns:
        bench = bench * row["In_Index"].fill_null(False).to_numpy()
    if bench.sum() > 0:
        bench = bench / bench.sum()

    sector = row["sector"].fill_null("Unknown").to_list() if "sector" in row.columns else ["Unknown"] * len(keep)
    return AssetInputs(
        date=date,
        tickers=keep,
        mu=mu_vec,
        cov=Sigma,
        betas=betas,
        factor_names=factor_names,
        adv_dollar=vec("adv_dollar_20d"),
        amihud=vec("amihud_illiq_60d"),
        sector=sector,
        benchmark=bench,
        info=info,
    )


# ---- measures of a weight vector --------------------------------------- #
def expected_return(w: np.ndarray, mu: np.ndarray) -> float:
    return float(w @ mu)


def variance(w: np.ndarray, cov: np.ndarray) -> float:
    with np.errstate(all="ignore"):  # spurious Accelerate BLAS warnings, see asset_inputs
        return float(w @ cov @ w)


def volatility(w: np.ndarray, cov: np.ndarray) -> float:
    return float(np.sqrt(max(variance(w, cov), 0.0)))


def sharpe_ratio(w: np.ndarray, mu: np.ndarray, cov: np.ndarray, rf: float = 0.0) -> float:
    """(w'mu - rf * sum w) / sqrt(w' Sigma w)."""
    vol = volatility(w, cov)
    return (expected_return(w, mu) - rf * float(np.sum(w))) / vol if vol > 0 else float("nan")


def tracking_error(w: np.ndarray, w_other: np.ndarray, cov: np.ndarray) -> float:
    """Ex-ante tracking error: sqrt((w - b)' Sigma (w - b))."""
    return volatility(np.asarray(w) - np.asarray(w_other), cov)


def covariance(w: np.ndarray, w_other: np.ndarray, cov: np.ndarray) -> float:
    with np.errstate(all="ignore"):
        return float(w @ cov @ w_other)


def correlation(w: np.ndarray, w_other: np.ndarray, cov: np.ndarray) -> float:
    """Ex-ante return correlation of two portfolios."""
    den = volatility(w, cov) * volatility(w_other, cov)
    return covariance(w, w_other, cov) / den if den > 0 else float("nan")


def beta_to(w: np.ndarray, w_other: np.ndarray, cov: np.ndarray) -> float:
    """Ex-ante beta of portfolio w on portfolio w_other."""
    v = variance(w_other, cov)
    return covariance(w, w_other, cov) / v if v > 0 else float("nan")


def factor_exposures(w: np.ndarray, betas: np.ndarray) -> np.ndarray:
    """Portfolio factor betas B'w (one per factor)."""
    return betas.T @ w


def weighted_average(w: np.ndarray, x: np.ndarray) -> float:
    """sum w x / sum w over stocks with a value (e.g. liquidity = adv_dollar)."""
    ok = ~np.isnan(x)
    s = np.sum(w[ok])
    return float(np.sum(w[ok] * x[ok]) / s) if s != 0 else float("nan")


def days_to_liquidate(
    w: np.ndarray, adv_dollar: np.ndarray, capital: float = 1e8, participation: float = 0.10
) -> np.ndarray:
    """Per-stock days to trade out of each position at `participation` of ADV."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.abs(w) * capital / (participation * adv_dollar)


def turnover(w: np.ndarray, w_prev: np.ndarray) -> float:
    """One-way turnover: half the sum of absolute weight changes."""
    return float(np.abs(np.asarray(w) - np.asarray(w_prev)).sum() / 2)


def effective_n(w: np.ndarray) -> float:
    """Effective number of holdings, (sum |w|)^2 / sum w^2."""
    w = np.asarray(w)
    s2 = float(np.sum(w**2))
    return float(np.sum(np.abs(w)) ** 2 / s2) if s2 > 0 else 0.0


def sector_weights(w: np.ndarray, sector: Sequence[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for wi, s in zip(w, sector):
        out[s] = out.get(s, 0.0) + float(wi)
    return out


def evaluate(
    w: np.ndarray,
    inputs: AssetInputs,
    others: Mapping[str, np.ndarray] | None = None,
    w_prev: np.ndarray | None = None,
    rf: float = 0.0,
    capital: float = 1e8,
    participation: float = 0.10,
) -> dict[str, float]:
    """Every ex-ante measure of `w` in one dict.

    Args:
        others: other portfolios {name: weights} to measure correlation and
            tracking error against. The benchmark (`inputs.benchmark`) is
            always included when it has weights.
        w_prev: previous weights, for turnover.
    """
    w = np.asarray(w, dtype=float)
    out = {
        "Expected_Return": expected_return(w, inputs.mu),
        "Volatility": volatility(w, inputs.cov),
        "Sharpe": sharpe_ratio(w, inputs.mu, inputs.cov, rf),
        "Liquidity_ADV": weighted_average(w, inputs.adv_dollar),
        "Amihud": weighted_average(w, inputs.amihud),
        "Max_Days_To_Liquidate": float(np.nanmax(days_to_liquidate(w, inputs.adv_dollar, capital, participation)[w != 0], initial=0.0)),
        "Effective_N": effective_n(w),
        "N_Holdings": int(np.sum(w != 0)),
        "Net_Weight": float(np.sum(w)),
    }
    out |= dict(zip(inputs.factor_names, factor_exposures(w, inputs.betas).tolist()))
    comps = dict(others or {})
    if inputs.benchmark.sum() > 0:
        comps.setdefault("Benchmark", inputs.benchmark)
    for name, v in comps.items():
        v = np.asarray(v, dtype=float)
        out[f"TE_{name}"] = tracking_error(w, v, inputs.cov)
        out[f"Corr_{name}"] = correlation(w, v, inputs.cov)
        out[f"Beta_{name}"] = beta_to(w, v, inputs.cov)
    if w_prev is not None:
        out["Turnover"] = turnover(w, w_prev)
    return out
