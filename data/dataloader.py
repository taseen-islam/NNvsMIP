"""Point-in-time feature panel for portfolio construction (Nasdaq-100).

One call returns everything as a long-format polars DataFrame
(one row per Date x Ticker x Interval):

    from dataloader import DataLoader, DataLoaderConfig, feature_columns, target_columns
    from nasdaq import NasdaqHoldings

    holdings = NasdaqHoldings().get_holdings("2020-01-01", "2025-12-31")
    cfg = DataLoaderConfig(
        tickers=holdings.tickers(), start="2020-01-01", end="2025-12-31",
        properties=list(DataLoader.PANEL_PROPERTIES),
        index_weights=holdings.to_polars(),     # optional: adds Weight / In_Index
    )
    panel = DataLoader(cfg).load()
    X, y = panel.select(feature_columns(panel)), panel.select(target_columns(panel))

Layers, in the order they are computed:
  1. Yahoo price history and derived returns (any interval).
  2. Fama-French factors, rolling factor exposures and residuals.
  3. Firm characteristics: size, value, profitability, investment, accruals, momentum.
  4. Market risk (Nasdaq-100 beta, realized vol) and analyst rating-change counts.
  5. Daily-only engineered features: return horizons, risk, liquidity, residual
     momentum. Defined in trading days, so they are computed for "1d" rows only.
  6. Cross-sectional transforms per (Interval, Date): winsorised z-scores, ranks,
     sector z-scores, and composite style scores. If ``index_weights`` is given,
     only index members on that date form the cross-section.
  7. Forward-looking targets (``fwd_*``, daily only). Never use these as inputs.
  8. Yahoo snapshot fields (``Ticker.info`` / analyst tables). NOT point-in-time.

Each feature is computed once. Where the two earlier modules overlapped, one
name was kept (e.g. ``Momentum`` = 12-1 momentum, ``Realized_Vol`` = window vol,
``Beta_NDX``, ``Net_Upgrades_90d``, ``Dollar_Volume``).

Rolling windows need history before ``start``. The loader fetches that warm-up
history automatically (up to ~3 years for the 36-month reversal) and trims it
off, so the output covers exactly [start, end).

Also here: ``feature_columns`` / ``target_columns`` (model inputs and targets),
``returns_matrix``, ``shrunk_covariance`` (Ledoit-Wolf) and ``factor_covariance``
(B Sigma_f B' + D), the covariance inputs an optimizer needs.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pandas_datareader.data as web
import polars as pl
import yfinance as yf
from numpy.lib.stride_tricks import sliding_window_view
from statsmodels.regression.rolling import RollingOLS

TRADING_DAYS = 252
G = "Ticker"  # per-ticker window key (daily features run on 1d rows only)
CS_KEYS = ["Interval", "Date"]  # one cross-section per interval and date


def _to_float(value) -> float | None:
    """float(value), or None for missing / non-numeric / infinite values."""
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _period_tag(period: str) -> str:
    return period.replace("+", "p")  # "+1y" -> "p1y"


# Analyst-estimate tables from yfinance, flattened to one column per
# (table, field, period): (yfinance attribute, fields kept, periods kept, prefix).
# Periods: 0q = current quarter, +1q = next quarter, 0y = current year, +1y = next year.
_ALL_PERIODS = ("0q", "+1q", "0y", "+1y")
ESTIMATE_SPECS = (
    ("growth_estimates", ("stockTrend",), _ALL_PERIODS, "GrowthEst"),
    ("earnings_estimate", ("avg", "numberOfAnalysts", "growth"), _ALL_PERIODS, "EpsEst"),
    ("revenue_estimate", ("avg", "growth"), _ALL_PERIODS, "RevEst"),
    (
        "eps_revisions",
        ("upLast7days", "upLast30days", "downLast30days", "downLast7Days"),
        ("0y", "+1y"),
        "EpsRev",
    ),
)
# % change in consensus EPS over 30 / 90 days (from yfinance's eps_trend table).
EPS_TREND_PERIODS = ("0y", "+1y")
ESTIMATE_COLUMNS = tuple(
    f"{prefix}_{col}_{_period_tag(p)}"
    for _, cols, periods, prefix in ESTIMATE_SPECS
    for col in cols
    for p in periods
) + tuple(f"EpsTrend_{d}d_{_period_tag(p)}" for p in EPS_TREND_PERIODS for d in (30, 90))


def _suffixed(names, suffixes) -> tuple[str, ...]:
    return tuple(f"{c}{s}" for s in suffixes for c in names)


def _target_names(horizons) -> tuple[str, ...]:
    return tuple(f"fwd_{k}_{tag}" for tag in horizons for k in ("ret", "vol")) + tuple(
        f"fwd_ret_{tag}_rank" for tag in horizons
    )


def _without(names, drop, keep=()) -> tuple[str, ...]:
    drop, keep = set(drop), set(keep)
    return tuple(p for p in names if p not in drop or p in keep)


@dataclass
class DataLoaderConfig:
    """Configuration for :class:`DataLoader`.

    Attributes:
        tickers: Stock tickers to pull, e.g. ["AAPL", "MSFT"].
        start: Start date (inclusive), "YYYY-MM-DD".
        end: End date (exclusive, per Yahoo Finance), "YYYY-MM-DD".
        properties: Properties/features to return. Empty -> all.
            ``DataLoader.PANEL_PROPERTIES`` is every point-in-time column.
        intervals: Yahoo Finance sampling intervals, e.g. ["1d", "1mo"].
            Data is pulled for each one. A single string is also accepted.
        beta_windows: Rolling-regression window (in periods) for factor
            exposures, Beta_NDX and Realized_Vol, per interval. Intervals not
            listed get null for those columns.
        fundamentals_lag_days: Days after a fiscal year-end before its
            financials are treated as known (avoids look-ahead bias).
        factor_lag_days: Ken French publishes factor returns 1.5-2.5 months
            late. On date t, the factor-based features (Alpha, Beta_*,
            idio_vol_60d, residual_mom) take the values estimated as of the
            last date <= t - factor_lag_days, so they only use factor data
            that was public by t. 0 disables the lag (contemporaneous, not
            computable in real time).
        winsor: Two-sided winsorisation quantile for cross-sectional z-scores.
        index_weights: Optional ``NasdaqPortfolio.to_polars()`` frame
            (Quarter, Ticker, Weight). Adds ``Weight`` and ``In_Index`` columns
            and restricts every cross-sectional statistic to index members.
    """

    tickers: list[str]
    start: str
    end: str
    properties: list[str] = field(default_factory=list)
    intervals: list[str] = field(default_factory=lambda: ["1d"])
    beta_windows: dict[str, int] = field(default_factory=lambda: {"1d": 60, "1mo": 36})
    fundamentals_lag_days: int = 90
    factor_lag_days: int = 90
    winsor: float = 0.01
    index_weights: pl.DataFrame | None = None

    def __post_init__(self) -> None:
        if isinstance(self.intervals, str):
            self.intervals = [self.intervals]


class DataLoader:
    """Builds the full feature panel described in the module docstring."""

    # ---- 1. Yahoo price history ------------------------------------------
    # Raw columns returned by yfinance (auto_adjust=False keeps "Adj Close").
    RAW_PROPERTIES = (
        "Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits",
    )  # fmt: skip
    DERIVED_PROPERTIES = (
        "Returns",  # simple total return of Adj Close
        "Log_Returns",  # log total return of Adj Close
        "Dollar_Volume",  # Close * Volume (USD traded)
    )

    # ---- 2. Fama-French factors and exposures -----------------------------
    # Factor returns (decimals), market-wide: identical across tickers.
    FF_5_FACTORS = ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF")
    FF_MOMENTUM = ("Mom",)
    FACTOR_PROPERTIES = FF_5_FACTORS + FF_MOMENTUM
    # Rolling OLS of (Returns - RF) on these factors.
    BETA_FACTORS = ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom")
    BETA_COLUMNS = tuple(f"Beta_{f}" for f in BETA_FACTORS)
    EXPOSURE_PROPERTIES = ("Alpha",) + BETA_COLUMNS
    RESIDUAL_PROPERTIES = (
        "ff_resid",  # Returns - RF - (Alpha + sum Beta_f * f), any interval
        "idio_vol_60d",  # 1d only: annualised std of ff_resid, 60 days
        "residual_mom",  # 1d only: sum / std of ff_resid over t-252..t-22
    )
    # Shifted by config.factor_lag_days so each row uses only published factor data.
    # (The factor returns and ff_resid stay same-day: they are realized values of
    # date t, like Returns, and are not model inputs.)
    FACTOR_LAGGED = EXPOSURE_PROPERTIES + ("idio_vol_60d", "residual_mom")

    # ---- 3. Firm characteristics (what the factors sort on) ---------------
    CHARACTERISTIC_PROPERTIES = (
        "Market_Cap",  # size (SMB):       split-adjusted Close * split-adjusted shares
        "log_mcap",  # ln(Market_Cap)
        "Book_to_Market",  # value (HML):  book equity / market cap (null if equity <= 0)
        "Profitability",  # (RMW):         (operating income - interest) / book equity
        "Investment",  # (CMA):            total-asset growth, year over year
        "Momentum",  # (Mom):              return from t-12m to t-1m
        "Accruals",  # quality:            (net income - operating cash flow) / total assets
    )

    # ---- 4. Market risk and analyst flow (point-in-time) ------------------
    MARKET_RISK_PROPERTIES = (
        "Beta_NDX",  # rolling beta of Returns vs ^NDX (window = beta_windows)
        "Realized_Vol",  # rolling std of Returns over the same window, annualised
    )
    # Trailing 90-day counts of Yahoo's dated rating changes, strictly before each date.
    ANALYST_PROPERTIES = ("Upgrades_90d", "Downgrades_90d", "Net_Upgrades_90d")

    # ---- 5. Daily-only engineered features (null for other intervals) -----
    RETURN_FEATURES = (
        "ret_1w", "ret_1m", "ret_3m", "ret_6m", "ret_12m",  # P_t / P_{t-n} - 1
        "mom_6_1",  # t-6m -> t-1m
        "lt_reversal_36_12",  # minus the t-36m -> t-12m return
        "dist_52w_high", "dist_52w_low", "ma_ratio_50_200",
        "rsi_14",  # Wilder RSI
    )  # fmt: skip
    RISK_FEATURES = (
        "vol_20d", "vol_252d",  # annualised std of Returns
        "downside_vol_60d",  # annualised semi-deviation below 0
        "skew_252d",
        "var_95_252d",  # historical 1-day 95% VaR, as a positive loss
        "max_drawdown_252d",  # worst peak-to-trough within the last 252 days (<= 0)
        "vol_of_vol",  # 60-day std of vol_20d
    )  # fmt: skip
    LIQUIDITY_FEATURES = (
        "adv_20d",  # mean shares traded
        "adv_dollar_20d",  # mean Dollar_Volume
        "amihud_illiq_60d",  # mean |Returns| per $1M traded
        "zero_vol_days_60d",
        "hl_spread_20d",  # Corwin-Schultz (2012) high-low spread estimate
        "turnover_20d",  # mean Dollar_Volume / Market_Cap
    )
    DAILY_FEATURES = (
        RETURN_FEATURES + RISK_FEATURES + LIQUIDITY_FEATURES + ("idio_vol_60d", "residual_mom")
    )

    # ---- 6. Cross-sectional transforms and composites ---------------------
    # Standardised per (Interval, Date) as <name>_z, <name>_rank, <name>_sector_z.
    CS_BASE = (
        "Momentum", "mom_6_1", "residual_mom", "ret_1m", "lt_reversal_36_12",
        "Realized_Vol", "idio_vol_60d", "Beta_NDX", "log_mcap", "Book_to_Market",
        "Profitability", "Investment", "Accruals", "amihud_illiq_60d",
        "Net_Upgrades_90d", "dist_52w_high",
    )  # fmt: skip
    CS_SUFFIXES = ("_z", "_rank", "_sector_z")
    CS_PROPERTIES = _suffixed(CS_BASE, CS_SUFFIXES)
    # Composite style scores: mean of signed z-scores (nulls skipped).
    COMPOSITES = {
        "momentum_score": (("Momentum", 1), ("residual_mom", 1)),
        "quality_score": (("Profitability", 1), ("Accruals", -1), ("Investment", -1)),
        "lowvol_score": (("Realized_Vol", -1), ("idio_vol_60d", -1), ("Beta_NDX", -1)),
    }
    COMPOSITE_PROPERTIES = tuple(COMPOSITES) + ("alpha_score",)

    # ---- 7. Targets (look ahead; daily only; never use as inputs) ---------
    TARGET_HORIZONS = {"1m": 21, "3m": 63}  # tag -> trading days
    TARGET_PROPERTIES = _target_names(TARGET_HORIZONS)

    # ---- 8. Yahoo SNAPSHOT properties (NOT point-in-time) -----------------
    # From Ticker.info and the analyst-estimate tables, which only exist as of
    # *today*. The same value is repeated on every date for a ticker, so as
    # features for past dates they leak future information. Fine for current
    # cross-sectional analysis, classification (sector/industry) and screening.
    INFO_NUMERIC_PROPERTIES = (
        # size
        "marketCap", "enterpriseValue", "floatShares", "sharesOutstanding",
        # value
        "trailingPE", "forwardPE", "priceToBook", "priceToSalesTrailing12Months",
        "enterpriseToEbitda", "enterpriseToRevenue", "dividendYield",
        # volatility / beta (beta is vs the S&P 500, ~5y monthly)
        "beta",
        # quality / profitability
        "returnOnEquity", "returnOnAssets", "grossMargins", "operatingMargins",
        "profitMargins", "debtToEquity", "currentRatio", "freeCashflow",
        # growth
        "revenueGrowth", "earningsGrowth",
        # sentiment / analyst
        "recommendationMean", "targetMeanPrice",
        # liquidity / crowding
        "averageVolume", "averageDailyVolume10Day", "shortPercentOfFloat",
        "shortRatio", "heldPercentInstitutions", "heldPercentInsiders",
    )  # fmt: skip
    INFO_STRING_PROPERTIES = ("sector", "industry")  # classification (text columns)
    # trailingEps / price and bookValue / price (both from info).
    YIELD_PROPERTIES = ("Earnings_Yield", "Book_Yield")
    ESTIMATE_PROPERTIES = ESTIMATE_COLUMNS
    SNAPSHOT_PROPERTIES = (
        INFO_NUMERIC_PROPERTIES + INFO_STRING_PROPERTIES + YIELD_PROPERTIES + ESTIMATE_PROPERTIES
    )

    ALL_PROPERTIES = (
        RAW_PROPERTIES
        + DERIVED_PROPERTIES
        + FACTOR_PROPERTIES
        + EXPOSURE_PROPERTIES
        + RESIDUAL_PROPERTIES
        + CHARACTERISTIC_PROPERTIES
        + MARKET_RISK_PROPERTIES
        + ANALYST_PROPERTIES
        + RETURN_FEATURES
        + RISK_FEATURES
        + LIQUIDITY_FEATURES
        + CS_PROPERTIES
        + COMPOSITE_PROPERTIES
        + TARGET_PROPERTIES
        + SNAPSHOT_PROPERTIES
    )
    # Everything point-in-time, plus the slow-changing sector / industry labels.
    PANEL_PROPERTIES = _without(ALL_PROPERTIES, SNAPSHOT_PROPERTIES, keep=INFO_STRING_PROPERTIES)
    # Added automatically when config.index_weights is given.
    INDEX_COLUMNS = ("Weight", "In_Index")

    # Yahoo interval -> Ken French dataset suffix. Other intervals have no
    # matching factor frequency, so factor/exposure columns are null for them.
    FF_FREQUENCY = {"1d": "_daily", "1mo": ""}
    PERIODS_PER_YEAR = {"1d": 252, "1wk": 52, "1mo": 12}
    CALENDAR_DAYS_PER_PERIOD = {"1d": 1.5, "1wk": 7.5, "1mo": 31.0}

    def __init__(self, config: DataLoaderConfig | dict):
        if isinstance(config, dict):
            config = DataLoaderConfig(**config)
        self.config = config
        self._cache: dict = {}
        self._validate()

    def _validate(self) -> None:
        if not self.config.tickers:
            raise ValueError("config.tickers must contain at least one ticker.")
        if not self.config.intervals:
            raise ValueError("config.intervals must contain at least one interval.")
        unknown = set(self.config.properties) - set(self.ALL_PROPERTIES)
        if unknown:
            raise ValueError(
                f"Unknown properties {sorted(unknown)}. "
                f"Available: {list(self.ALL_PROPERTIES)}"
            )
        min_window = len(self.BETA_FACTORS) + 2
        for interval, w in self.config.beta_windows.items():
            if w < min_window:
                raise ValueError(
                    f"beta_windows['{interval}']={w} is too small; need at least {min_window}."
                )
        if not 0 <= self.config.winsor < 0.5:
            raise ValueError("config.winsor must be in [0, 0.5).")
        if self.config.factor_lag_days < 0:
            raise ValueError("config.factor_lag_days must be >= 0.")
        w = self.config.index_weights
        if w is not None and not {"Quarter", "Ticker", "Weight"} <= set(w.columns):
            raise ValueError("config.index_weights needs columns Quarter, Ticker, Weight.")

    @property
    def properties(self) -> list[str]:
        """Requested properties, or every available one if none were given."""
        return list(dict.fromkeys(self.config.properties)) or list(self.ALL_PROPERTIES)

    # ------------------------------------------------------------------ #
    # Dependencies and warm-up
    # ------------------------------------------------------------------ #
    def _direct_deps(self, p: str) -> tuple[str, ...]:
        if p in self.CS_PROPERTIES:
            base = next(c for c in self.CS_BASE if p in (f"{c}_z", f"{c}_rank", f"{c}_sector_z"))
            return (base, "sector") if p.endswith("_sector_z") else (base,)
        if p in self.COMPOSITES:
            return tuple(f"{c}_z" for c, _ in self.COMPOSITES[p])
        if p == "alpha_score":
            return ("momentum_score", "Book_to_Market_z", "quality_score", "lowvol_score")
        if p == "ff_resid":
            return self.EXPOSURE_PROPERTIES + self.FACTOR_PROPERTIES
        if p in ("idio_vol_60d", "residual_mom"):
            return ("ff_resid",)
        if p in ("log_mcap", "turnover_20d", "Book_to_Market"):
            return ("Market_Cap",)
        if p == "Net_Upgrades_90d":
            return ("Upgrades_90d", "Downgrades_90d")
        if p.startswith("fwd_ret_") and p.endswith("_rank"):
            return (p[: -len("_rank")],)
        return ()

    def _required(self, props: list[str]) -> set[str]:
        """Requested properties plus everything they are computed from."""
        need, stack = set(), list(props)
        while stack:
            p = stack.pop()
            if p not in need:
                need.add(p)
                stack.extend(self._direct_deps(p))
        return need

    def _warmup_start(self, interval: str, need: set[str]) -> pd.Timestamp:
        """Earlier fetch start so rolling calculations are populated at `start`."""
        start = pd.Timestamp(self.config.start)
        ppy = self.PERIODS_PER_YEAR.get(interval)
        if ppy is None:
            return start  # unknown frequency: no warm-up
        window = self.config.beta_windows.get(interval, 0)
        periods = 2  # one-period returns
        if "Momentum" in need:
            periods = max(periods, ppy + 1)  # 12-month lookback
        if need & set(self.EXPOSURE_PROPERTIES + self.MARKET_RISK_PROPERTIES):
            periods = max(periods, window + 1)
        if interval == "1d":
            lookback = {
                "lt_reversal_36_12": 3 * TRADING_DAYS,
                "residual_mom": TRADING_DAYS + window,
                "idio_vol_60d": 60 + window,
                "vol_of_vol": 80,
            }
            daily = need & set(self.DAILY_FEATURES)
            if daily:
                periods = max(periods, max(lookback.get(p, TRADING_DAYS) for p in daily) + 1)
        days = int(periods * self.CALENDAR_DAYS_PER_PERIOD[interval]) + 14
        if need & set(self.FACTOR_LAGGED):
            days += self.config.factor_lag_days  # lagged values come from earlier dates
        return start - pd.Timedelta(days=days)

    @staticmethod
    def _asof(series_or_df, index: pd.DatetimeIndex):
        """Forward-fill an irregular time series onto `index` (as-of join)."""
        s = series_or_df[~series_or_df.index.duplicated(keep="last")].sort_index()
        return s.reindex(s.index.union(index)).ffill().reindex(index)

    # ------------------------------------------------------------------ #
    # Fetching (pandas, per ticker)
    # ------------------------------------------------------------------ #
    def _fetch_factors(
        self, interval: str, factors: list[str], start: pd.Timestamp
    ) -> pd.DataFrame | None:
        """Fama-French factors for an interval, or None if unsupported."""
        suffix = self.FF_FREQUENCY.get(interval)
        if suffix is None:
            print(
                f"Warning: no Fama-French factors at interval '{interval}' "
                f"(supported: {list(self.FF_FREQUENCY)}); factor and exposure "
                f"columns will be null."
            )
            return None

        def read(name: str) -> pd.DataFrame:
            tables = web.DataReader(
                name + suffix, "famafrench", start=start, end=self.config.end
            )
            out = tables[0] / 100  # percent -> decimal
            out.columns = [c.strip() for c in out.columns]
            return out

        parts = []
        if set(factors) & set(self.FF_5_FACTORS):
            parts.append(read("F-F_Research_Data_5_Factors_2x3"))
        if set(factors) & set(self.FF_MOMENTUM):
            parts.append(read("F-F_Momentum_Factor"))
        return pd.concat(parts, axis=1)

    @staticmethod
    def _split_adjust_shares(shares: pd.Series, splits: pd.Series | None) -> pd.Series:
        """Restate reported share counts in today's split-adjusted units.

        Yahoo's Close is divided by every later split, but share counts are as
        reported, so Close * shares is off by the split ratio before each split.
        Multiplying each report by the product of later split ratios fixes that.
        Around a split Yahoo also posts a mix of pre- and post-split counts on
        nearby days; those are snapped to the previous report's level.
        """
        s = shares.astype("float64")
        if splits is None or splits.empty:
            return s
        splits = splits[(splits > 0) & (splits != 1)]
        if splits.empty:
            return s
        sp_dates, ratios = splits.index.values, splits.to_numpy(dtype="float64")
        d = s.index.values
        later = sp_dates[None, :] > d[:, None]
        adj = s.to_numpy() * np.where(later, ratios[None, :], 1.0).prod(axis=1)
        near = np.timedelta64(45, "D")
        for i in range(1, len(adj)):
            prev, cur = adj[i - 1], adj[i]
            if not (prev > 0 and cur > 0):
                continue
            best = cur
            for r in ratios[np.abs(sp_dates - d[i]) <= near]:
                for cand in (cur * r, cur / r):
                    if abs(np.log(cand / prev)) < abs(np.log(best / prev)):
                        best = cand
            if best != cur and abs(np.log(best / prev)) < np.log(1.25):
                adj[i] = best
        return pd.Series(adj, index=s.index)

    def _fetch_shares(self, ticker: str, start: pd.Timestamp) -> pd.Series | None:
        """Split-adjusted shares outstanding over time (irregular reports), tz-naive."""
        key = ("shares", ticker, start)
        if key not in self._cache:
            shares = None
            try:
                t = yf.Ticker(ticker)
                # Reports are sparse, so reach back to catch the last one before `start`.
                raw = t.get_shares_full(start=start - pd.Timedelta(days=400), end=self.config.end)
                if raw is not None and len(raw):
                    raw.index = pd.DatetimeIndex(raw.index).tz_localize(None).normalize()
                    raw = raw.sort_index(kind="stable")
                    splits = t.splits
                    if splits is not None and len(splits):
                        splits.index = pd.DatetimeIndex(splits.index).tz_localize(None).normalize()
                    shares = self._split_adjust_shares(raw, splits)
            except Exception:
                shares = None
            self._cache[key] = shares
        return self._cache[key]

    def _fetch_fundamentals(self, ticker: str) -> pd.DataFrame | None:
        """Annual book equity, profitability, investment and accruals, indexed
        by the date each fiscal year becomes public (period end + reporting lag).
        Note: Yahoo only serves the last ~4-5 fiscal years."""
        key = ("fundamentals", ticker)
        if key not in self._cache:
            out = None
            try:
                t = yf.Ticker(ticker)
                bs, inc, cf = t.balance_sheet, t.income_stmt, t.cashflow

                def row(df: pd.DataFrame, name: str, index) -> pd.Series:
                    if df is not None and name in df.index:
                        return df.loc[name].astype("float64").reindex(index)
                    return pd.Series(np.nan, index=index)

                idx = bs.columns
                equity = row(bs, "Stockholders Equity", idx)
                assets = row(bs, "Total Assets", idx)
                op_income = row(inc, "Operating Income", idx)
                interest = row(inc, "Interest Expense", idx).abs().fillna(0.0)
                net_income = row(inc, "Net Income", idx)
                op_cash_flow = row(cf, "Operating Cash Flow", idx)
                # Ratios on negative or zero book equity are meaningless (FF drop them).
                book = equity.where(equity > 0)
                fund = pd.DataFrame(
                    {
                        "equity": book,
                        # Fama-French operating profitability: revenue - COGS - SG&A
                        # - interest expense, over book equity.
                        "Profitability": (op_income - interest) / book,
                        "assets": assets,
                        "Accruals": (net_income - op_cash_flow) / assets,
                    }
                )
                fund.index = pd.DatetimeIndex(fund.index)
                fund = fund.sort_index()
                # Asset growth only between consecutive fiscal years.
                gap = fund.index.to_series().diff().dt.days
                growth = fund["assets"] / fund["assets"].shift(1) - 1
                fund["Investment"] = growth.where(gap.between(300, 430))
                fund.index = fund.index + pd.Timedelta(days=self.config.fundamentals_lag_days)
                out = fund[["equity", "Profitability", "Investment", "Accruals"]]
            except Exception:
                out = None
            self._cache[key] = out
        return self._cache[key]

    def _fetch_snapshot(self, ticker: str, props: frozenset) -> dict:
        """Current Yahoo `info` fields and analyst-estimate tables (NOT point-in-time)."""
        key = ("snapshot", ticker)
        if key in self._cache:
            return self._cache[key]
        t = yf.Ticker(ticker)
        out: dict = {}

        info_props = (
            set(self.INFO_NUMERIC_PROPERTIES)
            | set(self.INFO_STRING_PROPERTIES)
            | set(self.YIELD_PROPERTIES)
        )
        if props & info_props:
            try:
                info = t.info or {}
            except Exception:
                info = {}
            for k in self.INFO_NUMERIC_PROPERTIES:
                out[k] = _to_float(info.get(k))
            for k in self.INFO_STRING_PROPERTIES:
                out[k] = info.get(k)
            price = _to_float(info.get("currentPrice") or info.get("regularMarketPrice"))
            eps, book = _to_float(info.get("trailingEps")), _to_float(info.get("bookValue"))
            out["Earnings_Yield"] = eps / price if eps is not None and price else None
            out["Book_Yield"] = book / price if book is not None and price else None

        if props & set(self.ESTIMATE_PROPERTIES):
            for attr, cols, periods, prefix in ESTIMATE_SPECS:
                try:
                    table = getattr(t, attr)
                except Exception:
                    continue
                if table is None or table.empty:
                    continue
                for col in cols:
                    for p in periods:
                        if col in table.columns and p in table.index:
                            out[f"{prefix}_{col}_{_period_tag(p)}"] = _to_float(table.loc[p, col])
            try:
                trend = t.eps_trend
                for p in EPS_TREND_PERIODS:
                    cur = _to_float(trend.loc[p, "current"])
                    for d in (30, 90):
                        past = _to_float(trend.loc[p, f"{d}daysAgo"])
                        # Divide by |past| so the sign means "estimate rose" even when past < 0.
                        out[f"EpsTrend_{d}d_{_period_tag(p)}"] = (
                            (cur - past) / abs(past) if cur is not None and past else None
                        )
            except Exception:
                pass
        self._cache[key] = out
        return out

    def _fetch_upgrade_dates(self, ticker: str) -> tuple[np.ndarray, np.ndarray]:
        """Sorted dates (datetime64[D]) of analyst upgrades and downgrades."""
        key = ("upgrades", ticker)
        if key not in self._cache:
            ups = downs = np.array([], dtype="datetime64[D]")
            try:
                ud = yf.Ticker(ticker).upgrades_downgrades
                if ud is not None and len(ud):
                    idx = pd.DatetimeIndex(ud.index)
                    if idx.tz is not None:
                        idx = idx.tz_localize(None)
                    action = ud["Action"].astype(str).str.lower().to_numpy()
                    days = idx.values.astype("datetime64[D]")
                    ups, downs = np.sort(days[action == "up"]), np.sort(days[action == "down"])
            except Exception:
                pass
            self._cache[key] = (ups, downs)
        return self._cache[key]

    def _fetch_benchmark_returns(self, interval: str, start: pd.Timestamp) -> pd.Series | None:
        """Returns of the Nasdaq-100 index (^NDX) at this interval."""
        key = ("benchmark", interval, start)
        if key not in self._cache:
            ret = None
            try:
                h = yf.Ticker("^NDX").history(
                    start=start, end=self.config.end, interval=interval, auto_adjust=False
                )
                if not h.empty:
                    h.index = pd.DatetimeIndex(h.index).tz_localize(None).normalize()
                    ret = h["Close"].pct_change(fill_method=None)
            except Exception:
                pass
            self._cache[key] = ret
        return self._cache[key]

    @staticmethod
    def _trailing_count(events: np.ndarray, dates: np.ndarray, days: int = 90) -> np.ndarray:
        """Events in [date - days, date): strictly before each date, so a same-day
        rating change can't leak into that day's row."""
        hi = np.searchsorted(events, dates, side="left")
        lo = np.searchsorted(events, dates - np.timedelta64(days, "D"), side="left")
        return (hi - lo).astype("float64")

    @staticmethod
    def _drop_incomplete_bar(df: pd.DataFrame, interval: str) -> pd.DataFrame:
        """Yahoo returns the still-running week/month as a bar; drop it."""
        today = pd.Timestamp.today().normalize()
        if interval == "1mo":
            period_end = df.index + pd.offsets.MonthEnd(0)
        elif interval == "1wk":
            period_end = df.index + pd.Timedelta(days=4)  # Monday -> Friday
        else:
            return df
        return df.loc[period_end < today]

    def _fetch_ticker(
        self,
        ticker: str,
        interval: str,
        need: set[str],
        factors: pd.DataFrame | None,
        fetch_start: pd.Timestamp,
    ) -> pd.DataFrame:
        """Layers 1-4 and 8 for one ticker, including warm-up rows."""
        df = yf.Ticker(ticker).history(
            start=fetch_start, end=self.config.end, interval=interval, auto_adjust=False
        )
        if df.empty:
            return df

        # Normalise index to tz-naive dates so tickers align cleanly.
        df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
        df.index.name = "Date"
        df = self._drop_incomplete_bar(df, interval)
        if df.empty:
            return df

        df["Returns"] = df["Adj Close"].pct_change(fill_method=None)
        df["Log_Returns"] = np.log(df["Adj Close"] / df["Adj Close"].shift(1))
        df["Dollar_Volume"] = df["Close"] * df["Volume"]  # both split-adjusted

        # Momentum: return from t-12m to t-1m (skips the latest month).
        ppy = self.PERIODS_PER_YEAR.get(interval)
        if ppy is not None:
            skip = max(ppy // 12, 1)
            df["Momentum"] = df["Adj Close"].shift(skip) / df["Adj Close"].shift(ppy) - 1

        window = self.config.beta_windows.get(interval)

        # Beta vs the Nasdaq-100 and realized volatility (own estimates, not Yahoo's).
        if window and "Beta_NDX" in need:
            ndx = self._fetch_benchmark_returns(interval, fetch_start)
            if ndx is not None:
                m = ndx.reindex(df.index)
                df["Beta_NDX"] = df["Returns"].rolling(window).cov(m) / m.rolling(window).var()
        if window and ppy is not None and "Realized_Vol" in need:
            df["Realized_Vol"] = df["Returns"].rolling(window).std() * np.sqrt(ppy)

        # Fama-French factors, then exposures estimated against them.
        if factors is not None:
            df = self._attach_factors(df, factors, interval)
            if window and need & set(self.EXPOSURE_PROPERTIES):
                df = df.join(self._rolling_exposures(df, window))

        # Size / value / profitability / investment / accruals.
        if "Market_Cap" in need:
            shares = self._fetch_shares(ticker, fetch_start)
            if shares is not None:
                df["Market_Cap"] = df["Close"] * self._asof(shares, df.index)
        if need & {"Book_to_Market", "Profitability", "Investment", "Accruals"}:
            fund = self._fetch_fundamentals(ticker)
            if fund is not None:
                aligned = self._asof(fund, df.index)
                df["Profitability"] = aligned["Profitability"]
                df["Investment"] = aligned["Investment"]
                df["Accruals"] = aligned["Accruals"]
                if "Market_Cap" in df:
                    df["Book_to_Market"] = aligned["equity"] / df["Market_Cap"]

        # Analyst rating changes: trailing 90-day counts (point-in-time).
        if need & set(self.ANALYST_PROPERTIES):
            ups, downs = self._fetch_upgrade_dates(ticker)
            days = df.index.values.astype("datetime64[D]")
            df["Upgrades_90d"] = self._trailing_count(ups, days)
            df["Downgrades_90d"] = self._trailing_count(downs, days)
            df["Net_Upgrades_90d"] = df["Upgrades_90d"] - df["Downgrades_90d"]

        # Yahoo snapshot values (constant per ticker; see SNAPSHOT_PROPERTIES).
        snap_props = need & set(self.SNAPSHOT_PROPERTIES)
        if snap_props:
            snap = self._fetch_snapshot(ticker, frozenset(need))
            for p in snap_props:
                value = snap.get(p)
                if p not in self.INFO_STRING_PROPERTIES and value is None:
                    value = np.nan
                df[p] = value
        return df

    @staticmethod
    def _attach_factors(df: pd.DataFrame, factors: pd.DataFrame, interval: str) -> pd.DataFrame:
        """Align factors to the stock's dates (by month for monthly data)."""
        if interval == "1mo":
            aligned = factors.reindex(df.index.to_period("M"))
            aligned.index = df.index
        else:
            aligned = factors.reindex(df.index)
        return df.join(aligned)

    def _rolling_exposures(self, df: pd.DataFrame, window: int) -> pd.DataFrame:
        """Rolling OLS of excess returns on the Fama-French factors.
        Rows lacking returns or factors get null exposures."""
        cols = list(self.BETA_FACTORS)
        names = {"const": "Alpha", **{f: f"Beta_{f}" for f in cols}}
        if not set(cols + ["RF"]) <= set(df.columns):
            return pd.DataFrame(np.nan, index=df.index, columns=list(names.values()))
        X = df[cols].copy()
        X.insert(0, "const", 1.0)
        data = pd.concat([(df["Returns"] - df["RF"]).rename("y"), X], axis=1).dropna()
        if len(data) < window:
            return pd.DataFrame(np.nan, index=df.index, columns=list(names.values()))
        params = RollingOLS(data["y"], data[["const"] + cols], window=window).fit().params
        return params.rename(columns=names).reindex(df.index)

    def _prefetch(self, need: set[str]) -> None:
        """Fetch per-ticker Yahoo snapshots / rating history in parallel
        (each is a separate slow request; results are cached)."""
        jobs = []
        if need & set(self.SNAPSHOT_PROPERTIES):
            frozen = frozenset(need)
            jobs.append(lambda t: self._fetch_snapshot(t, frozen))
        if need & set(self.ANALYST_PROPERTIES):
            jobs.append(self._fetch_upgrade_dates)
        if jobs:
            with ThreadPoolExecutor(max_workers=8) as pool:
                for fn in jobs:
                    list(pool.map(fn, self.config.tickers))

    def _to_polars(self, df: pd.DataFrame, ticker: str, interval: str) -> pl.DataFrame:
        n = len(df)
        data = {
            "Date": pl.Series("Date", df.index.to_numpy(dtype="datetime64[ns]")).cast(pl.Date),
            "Ticker": pl.Series("Ticker", [ticker] * n, dtype=pl.Utf8),
            "Interval": pl.Series("Interval", [interval] * n, dtype=pl.Utf8),
        }
        for c in df.columns:
            if c in self.INFO_STRING_PROPERTIES:
                data[c] = pl.Series(c, df[c].tolist(), dtype=pl.Utf8)
            elif c in self.ALL_PROPERTIES:
                data[c] = pl.Series(c, df[c].to_numpy(dtype="float64", na_value=np.nan))
        return pl.DataFrame(data)

    # ------------------------------------------------------------------ #
    # Feature layers (polars, whole panel)
    # ------------------------------------------------------------------ #
    def _add_row_features(self, df: pl.DataFrame) -> pl.DataFrame:
        """Row-wise features valid at any interval: log size and FF residual."""
        fitted = pl.col("Alpha") + pl.sum_horizontal(
            *[pl.col(b) * pl.col(f) for b, f in zip(self.BETA_COLUMNS, self.BETA_FACTORS)]
        )
        complete = pl.all_horizontal(
            *[pl.col(c).is_not_null() for c in self.EXPOSURE_PROPERTIES + self.BETA_FACTORS + ("RF",)]
        )
        return df.with_columns(
            pl.when(pl.col("Market_Cap") > 0).then(pl.col("Market_Cap").log()).alias("log_mcap"),
            # sum_horizontal skips nulls, so require every term explicitly.
            pl.when(complete).then(pl.col("Returns") - pl.col("RF") - fitted).alias("ff_resid"),
        )

    @staticmethod
    def _rolling_max_drawdown(prices: np.ndarray, window: int) -> np.ndarray:
        """Worst peak-to-trough decline with both peak and trough inside each window."""
        out = np.full(len(prices), np.nan)
        if len(prices) >= window:
            w = sliding_window_view(prices, window)
            peak = np.maximum.accumulate(w, axis=1)  # NaN propagates -> NaN result
            out[window - 1 :] = (w / peak - 1).min(axis=1)
        return out

    def _add_daily_features(self, d: pl.DataFrame) -> pl.DataFrame:
        """Layer 5 + targets on 1d rows (sorted by Ticker, Date)."""
        if d.is_empty():
            return d
        d = d.sort([G, "Date"])
        px, ret, resid = pl.col("Adj Close"), pl.col("Returns"), pl.col("ff_resid")
        dv = pl.col("Dollar_Volume")
        ann = np.sqrt(TRADING_DAYS)

        # Wilder RSI on Adj Close price changes.
        chg = px.diff()
        up = chg.clip(lower_bound=0).ewm_mean(alpha=1 / 14, adjust=False, min_samples=14)
        dn = (-chg).clip(lower_bound=0).ewm_mean(alpha=1 / 14, adjust=False, min_samples=14)
        rsi = pl.when((up + dn) > 0).then(100 * up / (up + dn)).when((up + dn) == 0).then(50.0)

        # Corwin-Schultz (2012) two-day high-low spread, negative estimates set to 0.
        h, lo = pl.col("High"), pl.col("Low")
        hl2 = (h / lo).log() ** 2
        beta_cs = hl2 + hl2.shift(1)
        gamma = (pl.max_horizontal(h, h.shift(1)) / pl.min_horizontal(lo, lo.shift(1))).log() ** 2
        k = 3 - 2 * np.sqrt(2)
        alpha_cs = ((2 * beta_cs).sqrt() - beta_cs.sqrt()) / k - (gamma / k).sqrt()
        spread = (2 * (alpha_cs.exp() - 1) / (1 + alpha_cs.exp())).clip(lower_bound=0)

        d = d.with_columns(
            # returns / momentum
            *[(px / px.shift(n) - 1).over(G).alias(name)
              for name, n in [("ret_1w", 5), ("ret_1m", 21), ("ret_3m", 63), ("ret_6m", 126), ("ret_12m", 252)]],
            (px.shift(21) / px.shift(126) - 1).over(G).alias("mom_6_1"),
            (1 - px.shift(252) / px.shift(756)).over(G).alias("lt_reversal_36_12"),
            (px / px.rolling_max(TRADING_DAYS) - 1).over(G).alias("dist_52w_high"),
            (px / px.rolling_min(TRADING_DAYS) - 1).over(G).alias("dist_52w_low"),
            (px.rolling_mean(50) / px.rolling_mean(200)).over(G).alias("ma_ratio_50_200"),
            rsi.over(G).alias("rsi_14"),
            # risk
            (ret.rolling_std(20) * ann).over(G).alias("vol_20d"),
            (ret.rolling_std(TRADING_DAYS) * ann).over(G).alias("vol_252d"),
            ((ret.clip(upper_bound=0) ** 2).rolling_mean(60).sqrt() * ann).over(G).alias("downside_vol_60d"),
            ret.rolling_skew(TRADING_DAYS).over(G).alias("skew_252d"),
            (-ret.rolling_quantile(0.05, interpolation="linear", window_size=TRADING_DAYS)).over(G).alias("var_95_252d"),
            # Fama-French residual risk and residual momentum (Blitz, Huij & Martens 2011)
            (resid.rolling_std(60) * ann).over(G).alias("idio_vol_60d"),
            (resid.shift(21).rolling_sum(231) / resid.shift(21).rolling_std(231)).over(G).alias("residual_mom"),
            # liquidity
            pl.col("Volume").rolling_mean(20).over(G).alias("adv_20d"),
            dv.rolling_mean(20).over(G).alias("adv_dollar_20d"),
            pl.when(dv > 0).then(ret.abs() / dv * 1e6)
            .rolling_mean(60, min_samples=30).over(G).alias("amihud_illiq_60d"),
            (pl.col("Volume") == 0).cast(pl.Float64).rolling_sum(60).over(G).alias("zero_vol_days_60d"),
            spread.rolling_mean(20, min_samples=10).over(G).alias("hl_spread_20d"),
            pl.when(pl.col("Market_Cap") > 0).then(dv / pl.col("Market_Cap"))
            .rolling_mean(20).over(G).alias("turnover_20d"),
            # targets: look ahead, never inputs
            *[(px.shift(-n) / px - 1).over(G).alias(f"fwd_ret_{tag}") for tag, n in self.TARGET_HORIZONS.items()],
            *[(ret.shift(-n).rolling_std(n) * ann).over(G).alias(f"fwd_vol_{tag}") for tag, n in self.TARGET_HORIZONS.items()],
        ).with_columns(
            pl.col("vol_20d").rolling_std(60).over(G).alias("vol_of_vol"),
        )  # fmt: skip

        mdd = np.full(d.height, np.nan)
        prices = d["Adj Close"].to_numpy().astype("float64")
        tick = d[G].to_numpy()
        bounds = np.concatenate([[0], np.flatnonzero(tick[1:] != tick[:-1]) + 1, [d.height]])
        for a, b in zip(bounds[:-1], bounds[1:]):
            mdd[a:b] = self._rolling_max_drawdown(prices[a:b], TRADING_DAYS)
        return d.with_columns(pl.Series("max_drawdown_252d", mdd))

    def _lag_factor_features(self, df: pl.DataFrame) -> pl.DataFrame:
        """Point-in-time factor features: the value on date t is the one
        estimated as of the last date <= t - factor_lag_days (per ticker)."""
        lag = self.config.factor_lag_days
        if lag == 0:
            return df
        cols = list(self.FACTOR_LAGGED)
        keys = ["Interval", "Ticker"]
        known = (
            df.select(*keys, pl.col("Date").dt.offset_by(f"{lag}d").alias("_known"), *cols)
            .sort("_known")
        )
        return (
            df.drop(cols).sort("Date")
            # Both sides are sorted by date just above, hence also within each ticker;
            # polars can't verify that per group, so skip its (warning-only) check.
            .join_asof(
                known, left_on="Date", right_on="_known", by=keys,
                strategy="backward", check_sortedness=False,
            )
            .drop("_known")
        )

    def _attach_index_weights(self, df: pl.DataFrame) -> pl.DataFrame:
        """Point-in-time benchmark weights. Quarter "2025Q1" holds the set fixed
        at the end of 2024Q4, so rows dated in 2025Q1 get those weights."""
        w = (
            self.config.index_weights.select("Quarter", "Ticker", pl.col("Weight").cast(pl.Float64))
            .group_by("Quarter", "Ticker").agg(pl.col("Weight").sum())
        )
        q = (pl.col("Date").dt.year().cast(pl.Utf8) + "Q" + pl.col("Date").dt.quarter().cast(pl.Utf8))
        return (
            df.with_columns(q.alias("_Quarter"))
            .join(w, left_on=["_Quarter", "Ticker"], right_on=["Quarter", "Ticker"], how="left")
            .with_columns(
                pl.col("Weight").is_not_null().alias("In_Index"), pl.col("Weight").fill_null(0.0)
            )
            .drop("_Quarter")
        )

    def _add_cross_sectional(self, df: pl.DataFrame) -> pl.DataFrame:
        """Layer 6: z-scores, ranks, sector z-scores, composites, target ranks."""
        member = "In_Index" in df.columns

        def universe(c: str) -> pl.Expr:
            col = pl.col(c).fill_nan(None)
            return pl.when(pl.col("In_Index")).then(col) if member else col

        def z(c: str, keys: list[str]) -> pl.Expr:
            v = universe(c)
            lo = v.quantile(self.config.winsor).over(keys)
            hi = v.quantile(1 - self.config.winsor).over(keys)
            x = v.clip(lo, hi)
            return (x - x.mean().over(keys)) / x.std().over(keys)

        def pct_rank(c: str) -> pl.Expr:
            v = universe(c)
            return v.rank().over(CS_KEYS) / v.count().over(CS_KEYS)

        exprs = []
        for c in self.CS_BASE:
            exprs += [
                z(c, CS_KEYS).alias(f"{c}_z"),
                pct_rank(c).alias(f"{c}_rank"),
                # Small sector groups give null (std of one value) or noisy values.
                pl.when(pl.col("sector").is_not_null())
                .then(z(c, CS_KEYS + ["sector"])).alias(f"{c}_sector_z"),
            ]
        exprs += [pct_rank(f"fwd_ret_{tag}").alias(f"fwd_ret_{tag}_rank") for tag in self.TARGET_HORIZONS]
        df = df.with_columns(exprs)
        # mean_horizontal skips nulls, so a name missing one input still gets a score.
        df = df.with_columns(
            pl.mean_horizontal(*[pl.col(f"{c}_z").fill_nan(None) * s for c, s in parts]).alias(name)
            for name, parts in self.COMPOSITES.items()
        )
        return df.with_columns(
            pl.mean_horizontal(
                "momentum_score", pl.col("Book_to_Market_z").fill_nan(None), "quality_score", "lowvol_score"
            ).alias("alpha_score")
        )

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def load(self) -> pl.DataFrame:
        """Return a long-format polars DataFrame:
        Date, Ticker, Interval, [Weight, In_Index], <properties...>.

        Tickers with no data in the window are skipped with a warning.
        Missing numeric values are null (never NaN).
        """
        props = self.properties
        need = self._required(props)
        # Exposures need every factor (plus RF) regardless of which are returned.
        wanted_factors = (
            list(self.FACTOR_PROPERTIES)
            if need & set(self.EXPOSURE_PROPERTIES)
            else [p for p in self.FACTOR_PROPERTIES if p in need]
        )

        snap_props = [
            p for p in props if p in self.SNAPSHOT_PROPERTIES and p not in self.INFO_STRING_PROPERTIES
        ]
        if snap_props:
            print(
                f"Warning: {len(snap_props)} requested properties are Yahoo snapshots "
                f"as of {pd.Timestamp.today():%Y-%m-%d}, repeated on every date. They are "
                f"not point-in-time; as features for past dates they leak future "
                f"information (see DataLoader.SNAPSHOT_PROPERTIES)."
            )
        self._prefetch(need)

        frames: list[pl.DataFrame] = []
        for interval in self.config.intervals:
            fetch_start = self._warmup_start(interval, need)
            factors = (
                self._fetch_factors(interval, wanted_factors, fetch_start)
                if wanted_factors
                else None
            )
            for ticker in self.config.tickers:
                df = self._fetch_ticker(ticker, interval, need, factors, fetch_start)
                if df.empty or not (df.index >= pd.Timestamp(self.config.start)).any():
                    print(f"Warning: no data for {ticker} at interval '{interval}'; skipping.")
                    continue
                frames.append(self._to_polars(df, ticker, interval))

        keys = {"Date": pl.Date, "Ticker": pl.Utf8, "Interval": pl.Utf8}
        if not frames:
            return pl.DataFrame(schema=keys)
        panel = pl.concat(frames, how="diagonal_relaxed")

        # Every base column exists from here on, so the feature layers never
        # depend on which properties were fetched; unfetched inputs are null.
        base = [p for p in self.ALL_PROPERTIES if p not in self.CS_PROPERTIES]
        panel = panel.with_columns(
            pl.lit(None, dtype=pl.Utf8 if c in self.INFO_STRING_PROPERTIES else pl.Float64).alias(c)
            for c in base
            if c not in panel.columns
        ).with_columns(pl.col(pl.Float64).fill_nan(None))

        panel = self._add_row_features(panel)
        daily = self._add_daily_features(panel.filter(pl.col("Interval") == "1d"))
        panel = pl.concat(
            [daily, panel.filter(pl.col("Interval") != "1d")], how="diagonal_relaxed"
        )
        panel = self._lag_factor_features(panel)
        if self.config.index_weights is not None:
            panel = self._attach_index_weights(panel)
        panel = self._add_cross_sectional(panel)

        index_cols = list(self.INDEX_COLUMNS) if "In_Index" in panel.columns else []
        return (
            panel.filter(pl.col("Date") >= pd.Timestamp(self.config.start).date())
            .select(*keys, *index_cols, *props)
            .with_columns(pl.col(pl.Float64).fill_nan(None))
            .sort(["Interval", "Ticker", "Date"])
        )


# ---------------------------------------------------------------------- #
# Model inputs / targets
# ---------------------------------------------------------------------- #
def feature_columns(df: pl.DataFrame, cs: str = "z", include_composites: bool = False) -> list[str]:
    """Point-in-time model inputs present in `df`, each represented once.

    Args:
        cs: Which version of each cross-sectional feature to use: "z" (default),
            "rank", "sector_z" or "raw". The other versions are left out, so the
            same signal never enters the model twice.
        include_composites: Also return the composite scores. They are averages
            of z-scores already in the list, so they are off by default.

    Excludes keys, raw prices and volumes, market-wide factor returns, inputs
    of other features (Market_Cap, ff_resid, raw rating counts), index weights,
    Yahoo snapshots (they leak future information) and the ``fwd_*`` targets.
    """
    if cs not in ("z", "rank", "sector_z", "raw"):
        raise ValueError("cs must be 'z', 'rank', 'sector_z' or 'raw'.")
    L = DataLoader
    excluded = {
        "Date", "Ticker", "Interval", *L.INDEX_COLUMNS, *L.RAW_PROPERTIES, *L.DERIVED_PROPERTIES,
        *L.FACTOR_PROPERTIES, *L.BETA_COLUMNS, "Market_Cap", "ff_resid",
        "Upgrades_90d", "Downgrades_90d", *L.SNAPSHOT_PROPERTIES, *L.TARGET_PROPERTIES,
    }  # fmt: skip
    keep_suffix = "" if cs == "raw" else f"_{cs}"
    for c in L.CS_BASE:
        excluded.update(f"{c}{s}" for s in ("",) + L.CS_SUFFIXES if s != keep_suffix)
    if not include_composites:
        excluded.update(L.COMPOSITE_PROPERTIES)
    return [
        c for c in df.columns
        if c not in excluded and not c.startswith("fwd_") and df.schema[c].is_numeric()
    ]  # fmt: skip


def target_columns(df: pl.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("fwd_")]


# ---------------------------------------------------------------------- #
# Covariance inputs for the optimizer (daily rows)
# ---------------------------------------------------------------------- #
def _daily(df: pl.DataFrame, end: str | None) -> pl.DataFrame:
    if "Interval" in df.columns:
        df = df.filter(pl.col("Interval") == "1d")
    return df.filter(pl.col("Date") <= pl.lit(end).str.to_date()) if end else df


def returns_matrix(
    df: pl.DataFrame, end: str | None = None, lookback: int = TRADING_DAYS
) -> tuple[list[str], np.ndarray]:
    """(tickers, T x N daily-return matrix) of the last `lookback` dates up to
    `end`, for tickers with no gaps in that window."""
    d = _daily(df, end)
    dates = d.select("Date").unique().sort("Date").tail(lookback)["Date"]
    wide = (
        d.filter(pl.col("Date").is_in(dates))
        .pivot(on="Ticker", index="Date", values="Returns")
        .sort("Date")
    )
    tickers = [c for c in wide.columns if c != "Date" and wide[c].null_count() == 0]
    return tickers, wide.select(tickers).to_numpy()


def shrunk_covariance(R: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf (2004) shrinkage of the sample covariance toward mu*I.
    Returns (annualised covariance, shrinkage intensity)."""
    T, N = R.shape
    X = R - R.mean(axis=0)
    S = X.T @ X / T
    mu = np.trace(S) / N
    d2 = np.sum((S - mu * np.eye(N)) ** 2) / N
    # sum_t ||x_t x_t' - S||_F^2 = sum_t ||x_t||^4 - T ||S||_F^2
    b2 = (np.sum(np.sum(X**2, axis=1) ** 2) - T * np.sum(S**2)) / (T**2 * N)
    b2 = min(b2, d2)
    shrink = 0.0 if d2 == 0 else b2 / d2
    return (shrink * mu * np.eye(N) + (1 - shrink) * S) * TRADING_DAYS, shrink


def factor_covariance(
    df: pl.DataFrame,
    tickers: list[str],
    date: str,
    lookback: int = TRADING_DAYS,
    factor_lag_days: int = 90,
) -> np.ndarray:
    """Factor-model covariance  B Sigma_f B' + D  (annualised), as of `date`.

    B: each ticker's latest *available* FF betas on or before `date` (the most
       recent rows are null while Ken French's library catches up); 0 if none.
    Sigma_f: sample covariance of the factor returns over the last `lookback`
       days published by `date`, i.e. dated <= date - factor_lag_days (use the
       same value as DataLoaderConfig.factor_lag_days). B and D come from the
       panel, which already applies that lag.
    D: diagonal of each ticker's latest squared idiosyncratic vol
       (``idio_vol_60d``); the cross-sectional mean if missing.
    Rows follow the order of `tickers`.
    """
    L = DataLoader
    d = _daily(df, date).filter(pl.col("Ticker").is_in(tickers)).sort("Date")
    order = pl.DataFrame({"Ticker": tickers})
    B = (
        order.join(
            d.drop_nulls(subset=list(L.BETA_COLUMNS)).group_by("Ticker").last(),
            on="Ticker", how="left", maintain_order="left",
        )
        .select(L.BETA_COLUMNS).fill_null(0.0).to_numpy()
    )
    idio = order.join(
        d.drop_nulls(subset=["idio_vol_60d"]).group_by("Ticker").last(),
        on="Ticker", how="left", maintain_order="left",
    )["idio_vol_60d"]
    idio = idio.fill_null(idio.mean()).fill_null(0.0).to_numpy()
    published = pd.Timestamp(date) - pd.Timedelta(days=factor_lag_days)
    F = (
        d.filter(pl.col("Date") <= published.date())
        .select("Date", *L.BETA_FACTORS).unique(subset="Date").sort("Date").drop_nulls()
        .tail(lookback).select(L.BETA_FACTORS).to_numpy()
    )
    sigma_f = np.cov(F, rowvar=False) * TRADING_DAYS
    return B @ sigma_f @ B.T + np.diag(idio**2)


if __name__ == "__main__":
    cfg = DataLoaderConfig(
        tickers=["AAPL", "MSFT", "NVDA"],
        start="2025-01-01",
        end="2026-11-01",
        properties=["Close", "Market_Cap", "Momentum", "Beta_Mkt-RF", "vol_20d", "Momentum_z", "fwd_ret_1m"],
        intervals=["1d", "1mo"],
    )
    print(DataLoader(cfg).load())
