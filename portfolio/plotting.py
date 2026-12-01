"""Matplotlib charts of portfolio performance and holdings.

Every function takes one or several `Backtest` results (or returns
DataFrames), draws on `ax` if given (otherwise a new figure), and returns
the Axes (or the Figure for multi-panel charts). Nothing is shown or saved:
call `plt.show()` or `fig.savefig(...)` yourself.
"""

from __future__ import annotations

from typing import Sequence, Union

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import polars as pl

from . import characteristics as ch
from . import metrics as m
from .backtest import Backtest

SeriesLike = Union[Backtest, pl.DataFrame]
PCT = mtick.PercentFormatter(1.0)


def _list(portfolios) -> list:
    return [portfolios] if isinstance(portfolios, (Backtest, pl.DataFrame)) else list(portfolios)


def _with_benchmark(portfolios, benchmark) -> list:
    ps = _list(portfolios)
    return ps + [benchmark] if benchmark is not None else ps


def _ax(ax, figsize=(10, 4.5)):
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


def _style(ax, title: str, ylabel: str = "", pct: bool = False, legend: bool = True):
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if pct:
        ax.yaxis.set_major_formatter(PCT)
    ax.grid(alpha=0.3)
    if legend and ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False)
    ax.figure.autofmt_xdate()
    return ax


def _line_kw(p, benchmark) -> dict:
    return {"color": "black", "ls": "--", "lw": 1.2} if p is benchmark else {"lw": 1.4}


# ---- performance ---------------------------------------------------------- #
def plot_cumulative_returns(portfolios, benchmark=None, log: bool = False, ax=None):
    """Growth of $1 (wealth) over time."""
    ax = _ax(ax)
    for i, p in enumerate(_with_benchmark(portfolios, benchmark)):
        f = m.returns_frame(p).with_columns(W=(1 + pl.col("Return")).cum_prod())
        ax.plot(f["Date"], f["W"], label=m.name_of(p, f"portfolio_{i}"), **_line_kw(p, benchmark))
    if log:
        ax.set_yscale("log")
    ax.axhline(1.0, color="grey", lw=0.8)
    return _style(ax, "Cumulative return (growth of $1)", "Wealth")


def plot_drawdowns(portfolios, benchmark=None, ax=None):
    """Decline from the running peak over time."""
    ax = _ax(ax)
    for i, p in enumerate(_with_benchmark(portfolios, benchmark)):
        d = m.drawdowns(p)
        ax.plot(d["Date"], d["Drawdown"], label=m.name_of(p, f"portfolio_{i}"), **_line_kw(p, benchmark))
    return _style(ax, "Drawdown", pct=True)


def plot_rolling(portfolios, metric: str = "Volatility", window: int = 63, rf: float = 0.0,
                 benchmark=None, ax=None):
    """Rolling annualised Return, Volatility or Sharpe over `window` days."""
    if metric not in ("Return", "Volatility", "Sharpe"):
        raise ValueError("metric must be 'Return', 'Volatility' or 'Sharpe'.")
    ax = _ax(ax)
    for i, p in enumerate(_with_benchmark(portfolios, benchmark)):
        r = m.rolling_metrics(p, window, rf)
        ax.plot(r["Date"], r[metric], label=m.name_of(p, f"portfolio_{i}"), **_line_kw(p, benchmark))
    if metric == "Sharpe":
        ax.axhline(0, color="grey", lw=0.8)
    return _style(ax, f"Rolling {window}-day {metric.lower()}", pct=metric != "Sharpe")


def plot_rolling_relative(portfolios, benchmark, metric: str = "Tracking_Error",
                          window: int = 63, ax=None):
    """Rolling Correlation, Beta, Tracking_Error or Active_Return versus `benchmark`."""
    if metric not in ("Correlation", "Beta", "Tracking_Error", "Active_Return"):
        raise ValueError("metric must be Correlation, Beta, Tracking_Error or Active_Return.")
    ax = _ax(ax)
    for i, p in enumerate(_list(portfolios)):
        r = m.rolling_relative(p, benchmark, window)
        ax.plot(r["Date"], r[metric], label=m.name_of(p, f"portfolio_{i}"))
    bname = m.name_of(benchmark, "benchmark")
    pct = metric in ("Tracking_Error", "Active_Return")
    return _style(ax, f"Rolling {window}-day {metric.replace('_', ' ').lower()} vs {bname}", pct=pct)


def plot_period_returns(portfolios, every: str = "1mo", benchmark=None, ax=None):
    """Grouped bars of compounded returns per period (month, quarter, year)."""
    ps = _with_benchmark(portfolios, benchmark)
    ax = _ax(ax, figsize=(12, 4.5))
    wide = None
    for i, p in enumerate(ps):
        f = m.period_returns(p, every).rename({"Return": m.name_of(p, f"portfolio_{i}")})
        wide = f if wide is None else wide.join(f, on="Period", how="full", coalesce=True)
    wide = wide.sort("Period")
    names = [c for c in wide.columns if c != "Period"]
    x = np.arange(wide.height)
    width = 0.8 / len(names)
    for k, n in enumerate(names):
        ax.bar(x + (k - (len(names) - 1) / 2) * width, wide[n].fill_null(0).to_numpy(), width, label=n)
    fmt = "%Y" if every.endswith("y") else "%Y-%m"
    ax.set_xticks(x, [d.strftime(fmt) for d in wide["Period"].to_list()], rotation=90)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_title(f"Returns per {every} period")
    ax.yaxis.set_major_formatter(PCT)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(frameon=False)
    return ax


def plot_return_distribution(portfolios, benchmark=None, bins: int = 60, ax=None):
    """Histogram of daily returns."""
    ax = _ax(ax)
    for i, p in enumerate(_with_benchmark(portfolios, benchmark)):
        ax.hist(m.returns_frame(p)["Return"].to_numpy(), bins=bins, alpha=0.45,
                label=m.name_of(p, f"portfolio_{i}"))
    ax.set_title("Distribution of daily returns")
    ax.xaxis.set_major_formatter(PCT)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    return ax


def plot_risk_return(portfolios, benchmark=None, rf: float = 0.0, ax=None):
    """Annualised volatility (x) against annualised return (y), labelled with Sharpe."""
    ax = _ax(ax, figsize=(6.5, 5))
    for i, p in enumerate(_with_benchmark(portfolios, benchmark)):
        vol, ret = m.annualized_volatility(p), m.annualized_return(p)
        kw = {"marker": "s", "color": "black"} if p is benchmark else {"marker": "o"}
        ax.scatter(vol, ret, s=60, **kw)
        ax.annotate(f"{m.name_of(p, f'portfolio_{i}')}\nSharpe {m.sharpe_ratio(p, rf):.2f}",
                    (vol, ret), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.xaxis.set_major_formatter(PCT)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xlabel("Annualised volatility")
    ax.set_ylabel("Annualised return")
    ax.set_title("Risk and return")
    ax.grid(alpha=0.3)
    return ax


def plot_correlation_matrix(portfolios, ax=None):
    """Heatmap of the pairwise correlation of daily returns."""
    ps = _list(portfolios)
    C = m.correlation_matrix(ps)
    names = C["Portfolio"].to_list()
    M = C.select(names).to_numpy()
    ax = _ax(ax, figsize=(1.1 * len(names) + 3, 1.0 * len(names) + 2))
    im = ax.imshow(M, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(M[i, j]) > 0.6 else "black")
    ax.figure.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("Correlation of daily returns")
    return ax


# ---- holdings ---------------------------------------------------------- #
def plot_weights(bt: Backtest, top: int = 10, panel: pl.DataFrame | None = None,
                 by: str = "Ticker", ax=None):
    """Stacked area of weights over time.

    by="Ticker": the `top` largest average holdings, the rest as "Other".
    by="sector": weight per sector (needs `panel`).
    """
    ax = _ax(ax, figsize=(11, 5))
    if by == "Ticker":
        w = ch.weights_frame(bt)
        keep = (w.group_by("Ticker").agg(pl.col("Weight").sum()).sort("Weight", descending=True)
                .head(top)["Ticker"].to_list())
        w = w.with_columns(pl.when(pl.col("Ticker").is_in(keep)).then(pl.col("Ticker"))
                           .otherwise(pl.lit("Other")).alias("Group"))
        order = keep + (["Other"] if w["Group"].eq("Other").any() else [])
    else:
        if panel is None:
            raise ValueError("by='sector' needs the panel.")
        w = ch.sector_weights(bt, panel, by).rename({by: "Group"})
        order = (w.group_by("Group").agg(pl.col("Weight").sum()).sort("Weight", descending=True)
                 ["Group"].to_list())
    wide = (w.group_by("Date", "Group").agg(pl.col("Weight").sum())
            .pivot(on="Group", index="Date", values="Weight").sort("Date").fill_null(0.0))
    order = [g for g in order if g in wide.columns]
    palette = plt.get_cmap("tab20").colors
    colors = ["lightgrey" if g == "Other" else palette[i % len(palette)] for i, g in enumerate(order)]
    ax.stackplot(wide["Date"].to_numpy(), *[wide[g].to_numpy() for g in order], labels=order,
                 colors=colors, alpha=0.9)
    ax.set_xlim(wide["Date"].min(), wide["Date"].max())
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=8)
    return _style(ax, f"{bt.name}: weights by {by.lower()}", pct=True, legend=False)


def plot_concentration(portfolios, ax=None):
    """Effective number of holdings over time (1 / sum w^2)."""
    ax = _ax(ax)
    for p in _list(portfolios):
        c = ch.concentration(p)
        ax.plot(c["Date"], c["Effective_N"], label=p.name)
    return _style(ax, "Effective number of holdings")


def plot_turnover(portfolios, ax=None):
    """Turnover (sum |w change|) on each trade date, excluding the initial purchase."""
    ax = _ax(ax)
    for p in _list(portfolios):
        t = p.returns.slice(1).filter(pl.col("Turnover") > 1e-12)
        ax.plot(t["Date"], t["Turnover"], marker="o", ms=3, lw=1, label=p.name)
    return _style(ax, "Turnover per trade date (sum of |weight changes|)", pct=True)


# ---- exposures and liquidity --------------------------------------------- #
def _grid(n: int, ncols: int = 2, height: float = 3.0):
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, height * nrows), squeeze=False)
    for a in axes.flat[n:]:
        a.set_visible(False)
    return fig, axes.flat


def plot_exposures(portfolios, panel: pl.DataFrame, columns: Sequence[str],
                   normalize: bool = True, benchmark=None, title: str = "Portfolio characteristics"):
    """One panel per characteristic: the portfolios' weighted value over time
    (any panel column, e.g. Momentum_z, log_mcap, adv_dollar_20d)."""
    ps = _with_benchmark(portfolios, benchmark)
    fig, axes = _grid(len(columns))
    data = [(p, ch.exposures(p, panel, columns, normalize)) for p in ps]
    for ax, c in zip(axes, columns):
        for p, e in data:
            ax.plot(e["Date"], e[c], label=p.name, **_line_kw(p, benchmark))
        _style(ax, c, legend=False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_factor_exposures(portfolios, panel: pl.DataFrame, benchmark=None,
                          columns: Sequence[str] = ch.FACTOR_BETAS):
    """Portfolio Fama-French betas (sum w beta) over time, one panel per factor."""
    return plot_exposures(portfolios, panel, columns, normalize=False, benchmark=benchmark,
                          title="Factor exposures (portfolio betas)")


def plot_liquidity(portfolios, panel: pl.DataFrame, capital: float = 1e8,
                   participation: float = 0.10, benchmark=None):
    """ADV, Amihud illiquidity, spread and days to liquidate over time."""
    ps = _with_benchmark(portfolios, benchmark)
    cols = ["ADV_Dollar", "Amihud", "Spread", "Days_To_Liquidate"]
    titles = {
        "ADV_Dollar": "Weighted avg. daily dollar volume (USD)",
        "Amihud": "Weighted Amihud illiquidity (lower = more liquid)",
        "Spread": "Weighted bid-ask spread estimate",
        "Days_To_Liquidate": f"Days to liquidate (${capital:,.0f}, {participation:.0%} of ADV)",
    }
    fig, axes = _grid(len(cols))
    data = [(p, ch.liquidity(p, panel, capital, participation)) for p in ps]
    for ax, c in zip(axes, cols):
        for p, e in data:
            ax.plot(e["Date"], e[c], label=p.name, **_line_kw(p, benchmark))
        _style(ax, titles[c], pct=c == "Spread", legend=False)
        if c == "ADV_Dollar":
            ax.set_yscale("log")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Liquidity")
    fig.tight_layout()
    return fig


# ---- one-page report ------------------------------------------------------ #
def plot_tearsheet(portfolios, benchmark=None, window: int = 63, rf: float = 0.0):
    """Cumulative return, drawdown, rolling volatility, rolling Sharpe and, with
    a benchmark, rolling tracking error and correlation."""
    n = 6 if benchmark is not None else 4
    fig, axes = _grid(n, ncols=2, height=3.6)
    plot_cumulative_returns(portfolios, benchmark, ax=axes[0])
    plot_drawdowns(portfolios, benchmark, ax=axes[1])
    plot_rolling(portfolios, "Volatility", window, rf, benchmark, ax=axes[2])
    plot_rolling(portfolios, "Sharpe", window, rf, benchmark, ax=axes[3])
    if benchmark is not None:
        plot_rolling_relative(portfolios, benchmark, "Tracking_Error", window, ax=axes[4])
        plot_rolling_relative(portfolios, benchmark, "Correlation", window, ax=axes[5])
    for a in list(axes)[1:n]:
        if a.get_legend():
            a.get_legend().remove()
    fig.tight_layout()
    return fig
