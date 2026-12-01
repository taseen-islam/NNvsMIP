"""Instances built from the Nasdaq-100 panel (data/cache/panel.parquet).

    from data.real_instances import RealMarket
    market = RealMarket.load()
    inst = market.instance("2025-09-02", SynthSpec(level="factor"), seed=0)

One instance per trading date, using only information available on that date:

    universe   index members with a full set of Fama-French betas and an
               idiosyncratic volatility estimate
    B          the six rolling Fama-French betas (already lagged by the factor
               publication delay inside the panel)
    Sigma_f    annualised covariance of the daily factor returns over the last
               `lookback` days that were published by the date (date - 90 days)
    d          idio_vol_60d squared (annualised residual variance)
    b          Nasdaq-100 weights of the universe, rescaled to sum to 1
    alpha      the panel's composite `alpha_score`
    sector     Yahoo sector labels (sector bands at level "full")

Cardinality, bounds, exposure bands, tilts and the turnover limit are drawn by
`data.synthetic.portfolio_targets`, the same code the synthetic generator
uses, so real and synthetic instances differ in the market data only.
"""

from __future__ import annotations

import datetime as dt
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.synthetic import SynthSpec, portfolio_targets  # noqa: E402
from mip.formulation import Instance  # noqa: E402

FACTORS = ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom")
BETAS = tuple(f"Beta_{f}" for f in FACTORS)
PANEL = ROOT / "data" / "cache" / "panel.parquet"
FIRST_DATE = dt.date(2024, 7, 1)  # earlier dates have too few published factor returns


@dataclass
class RealMarket:
    """The panel columns the instances need, loaded once."""

    panel: pl.DataFrame
    factors: pl.DataFrame  # Date + the six daily factor returns (one row per date)
    dates: list

    @classmethod
    def load(cls, path: str | Path = PANEL) -> "RealMarket":
        cols = ["Date", "Ticker", "Weight", "In_Index", "alpha_score", "idio_vol_60d", "sector", *BETAS, *FACTORS]
        panel = pl.read_parquet(path, columns=cols + ["Interval"]).filter(pl.col("Interval") == "1d").drop("Interval")
        factors = panel.select("Date", *FACTORS).drop_nulls().unique(subset="Date").sort("Date")
        dates = [d for d in panel["Date"].unique().sort().to_list() if d >= FIRST_DATE]
        return cls(panel=panel, factors=factors, dates=dates)

    def trading_date(self, date) -> dt.date:
        """Last trading date on or before `date`."""
        date = dt.date.fromisoformat(date) if isinstance(date, str) else date
        prior = [d for d in self.dates if d <= date]
        if not prior:
            raise ValueError(f"No usable trading date on or before {date}.")
        return prior[-1]

    def market(self, date, lookback: int = 252, factor_lag_days: int = 90) -> dict:
        """Point-in-time market data for one date."""
        date = self.trading_date(date)
        rows = (
            self.panel.filter((pl.col("Date") == date) & pl.col("In_Index"))
            .drop_nulls(subset=[*BETAS, "idio_vol_60d"])
            .filter(pl.col("Weight") > 0)
            .sort("Ticker")
        )
        published = date - dt.timedelta(days=factor_lag_days)
        F = self.factors.filter(pl.col("Date") <= published).tail(lookback).select(FACTORS).to_numpy()
        if F.shape[0] < 40:
            raise ValueError(f"{date}: only {F.shape[0]} published factor returns.")
        b = rows["Weight"].to_numpy().astype(float)
        return dict(
            date=date,
            tickers=rows["Ticker"].to_list(),
            B=rows.select(BETAS).to_numpy().astype(float),
            Sigma_f=np.cov(F, rowvar=False) * 252.0,
            d=rows["idio_vol_60d"].to_numpy().astype(float) ** 2,
            b=b / b.sum(),
            alpha=rows["alpha_score"].fill_null(0.0).to_numpy().astype(float),
            sector=np.array(rows["sector"].fill_null("Unknown").to_list()),
        )

    def instance(self, date, spec: SynthSpec = SynthSpec(), seed: int = 0, w_prev: dict | None = None,
                 name: str | None = None) -> Instance:  # fmt: skip
        """An instance for `date`. `spec` supplies the constraint distribution
        (use (v, v) ranges for fixed targets). `w_prev` ({ticker: weight})
        replaces the random previous portfolio at level "full"."""
        mk = self.market(date)
        rng = np.random.default_rng(seed)
        t = portfolio_targets(rng, spec, mk["B"], mk["b"], mk["alpha"], mk["sector"])
        if w_prev is not None and spec.level == "full":
            t["w_prev"] = np.array([float(w_prev.get(tk, 0.0)) for tk in mk["tickers"]])
        meta = {
            "source": "real", "date": mk["date"].isoformat(), "tickers": mk["tickers"],
            "sector": mk["sector"].tolist(), "seed": seed, **t.pop("meta"),
        }  # fmt: skip
        return Instance(
            name=name or f"ndx-{mk['date'].isoformat()}-{spec.level}-{seed}",
            B=mk["B"], Sigma_f=mk["Sigma_f"], d=mk["d"], b=mk["b"], meta=meta, **t,
        )  # fmt: skip


def backtest_spec(level: str = "factor", n_names: int = 25, n_universe: int = 92) -> SynthSpec:
    """Fixed targets for the out-of-sample backtest: about `n_names` holdings,
    exposure bands of 0.08 loading standard deviations around the benchmark's
    own exposures (no tilts) and an alpha floor 0.10 score deviations above it."""
    f = n_names / n_universe
    return SynthSpec(
        level=level, k_frac=(f, f), upper_mult=(3.5, 3.5), lower_mult=(0.2, 0.2), band=(0.08, 0.08),
        tilt=0.0, alpha_tilt=(0.10, 0.10), sector_band=(0.05, 0.05), turnover=(0.30, 0.30),
    )  # fmt: skip
