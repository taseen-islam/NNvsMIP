# DataLoader Feature Reference

Every column that `DataLoader.load()` (in `dataloader.py`) can return, in the order of `DataLoader.ALL_PROPERTIES`.
The output is a long-format polars DataFrame with one row per **Date × Ticker × Interval**. Each feature appears once: where two names used to describe the same number, one was kept (see [Removed duplicates](#removed-duplicates)).

`DataLoader.PANEL_PROPERTIES` selects every point-in-time column plus `sector` / `industry`. `feature_columns(panel)` returns the model inputs, with one version of each cross-sectional feature and no targets or snapshots. `target_columns(panel)` returns the `fwd_*` targets. For what the saved `cache/panel.parquet` contains, which columns to use as inputs, targets and risk inputs, and their coverage and value ranges, see [the appendix](#appendix-what-is-in-cachepanelparquet).

## How to read the tables

**Type**: polars dtype. All numeric features are `Float64` and missing values are `null` (never `NaN`).

**Point-in-time (PIT)?**

| Value | Meaning |
|---|---|
| **Yes** | The value on a date uses only information available on that date (fundamentals are delayed by `fundamentals_lag_days`, default 90). Safe as a historical feature. |
| **Snapshot** | The value was fetched *today* and is **repeated on every date** for that ticker. Using it as a feature for past dates leaks future information. Fine for current cross-sections, screening and sector labels. |
| **Yes (lagged)** | Point-in-time because of `factor_lag_days` (default 90). The value on date t is the estimate as of the last date <= t - 90 days, so it uses only Fama-French data already published by t (Ken French publishes 1.5-2.5 months late). Safe as a historical feature. With `factor_lag_days=0` these become same-day estimates that could not have been computed on that day. |
| **Realized, published late** | The value of date t itself (e.g. that day's factor return), but only published about 1.5-2.5 months later. Fine for analysis, attribution and covariance estimation, but **not** a model input on date t. The latest ~2 months are null. |

**Conventions**
- Returns, margins, yields and factor values are **decimals** (0.05 = 5%) unless a row says otherwise.
- `Interval` is the Yahoo sampling interval (`1d`, `1wk`, `1mo`, ...). For monthly data, `Date` is the first day of the month.
- "Window" means `beta_windows[interval]` in the config (default 60 periods for `1d`, 36 for `1mo`). Intervals with no window get null for window-based features.
- Rolling features use history from *before* `start` (a warm-up period that is fetched and then trimmed, up to about 3 years for `lt_reversal_36_12`), so they are populated from your first date.
- Sections 9-11 and 14 are defined in trading days, so they are computed for `1d` rows only and are null at other intervals. Everything else works at any interval.
- For `1wk` / `1mo`, the still-running week or month is dropped. Its bar would hold a partial-period return.
- Properties with the same stem are grouped: for example `Beta_*` is one row per factor.

---

## 1. Keys (always returned)

| Feature | Type | PIT? | What it is | Easily confused with |
|---|---|---|---|---|
| `Date` | Date | n/a | Start of the period the row describes (the trading day for `1d`, first day of the month for `1mo`). | `Snapshot_Date` in `nasdaq.py` output, which is the date a *portfolio weight* was filed, not a price date. |
| `Ticker` | String | n/a | Yahoo Finance symbol (share-class dots become dashes, e.g. `BRK-B`). | Company name; one company can have several tickers (`GOOG` and `GOOGL` are separate rows). |
| `Weight` | Float64 | Yes | Only when `index_weights` is passed. The ticker's Nasdaq-100 weight for the row's quarter (0 when not a member). Quarter `2025Q1` uses the holdings set at the end of 2024Q4. | `Market_Cap` (dollar size, not index weight). |
| `In_Index` | Boolean | Yes | Only when `index_weights` is passed. True if the ticker is in the index that quarter. When this column exists, every cross-sectional statistic (sections 12-14) uses members only, and non-members get null there. Filter on it to avoid survivorship bias. | `Weight > 0` (same thing). |
| `Interval` | String | n/a | Sampling interval the row was pulled at. Only varies if you pass several `intervals`. | `Date`'s granularity; the same date can appear once per interval. |

---

## 2. Raw price data (from `yfinance` history, `auto_adjust=False`)

| Feature | Type | PIT? | What it is | Easily confused with |
|---|---|---|---|---|
| `Open` | Float64 | Yes | First traded price of the period (USD). | `Close`; for `1mo` it is the first open of the month, not the prior close. |
| `High` | Float64 | Yes | Highest traded price in the period (USD). | n/a |
| `Low` | Float64 | Yes | Lowest traded price in the period (USD). | n/a |
| `Close` | Float64 | Yes | Last traded price of the period (USD). **Adjusted for splits but not for dividends.** | `Adj Close`: the two match until a dividend, then `Adj Close` is lower for all earlier dates. Use `Close` for price levels and market cap, `Adj Close` for returns. |
| `Adj Close` | Float64 | Yes | `Close` adjusted for splits **and dividends**, so ratios of consecutive values are total returns. | `Close`. Do not multiply `Adj Close` by shares to get market cap (it is back-adjusted and drifts from the real price). |
| `Volume` | Float64 | Yes | Shares traded in the period (summed for `1wk`/`1mo`). | `averageVolume` (a snapshot average of daily volume), `Dollar_Volume` (volume times price). |
| `Dividends` | Float64 | Yes | Cash dividend **per share** paid in the period (USD); 0 when none. | `dividendYield` (a snapshot ratio of annual dividends to price, in percent). |
| `Stock Splits` | Float64 | Yes | Split ratio on the date, 0 when none (4.0 = 4-for-1). | n/a |

---

## 3. Derived price features (computed from the raw data, per ticker)

| Feature | Type | PIT? | What it is | Easily confused with |
|---|---|---|---|---|
| `Returns` | Float64 | Yes | Simple total return of `Adj Close` versus the previous period: `P_t / P_{t-1} - 1`. | `Log_Returns` (nearly equal for small moves, differs for large ones); `Momentum` (a 12-month return, not one period). |
| `Log_Returns` | Float64 | Yes | `ln(P_t / P_{t-1})` of `Adj Close`. Additive across time; `Returns` is not. | `Returns`: log returns are smaller than simple returns when positive, larger in magnitude when negative. |
| `Dollar_Volume` | Float64 | Yes | `Close * Volume`: USD value traded in the period. | `Volume` (shares, not dollars); `averageVolume` (snapshot, shares). |

---

## 4. Fama-French factors (market-wide, from Ken French's data library)

These are **returns of long-short portfolios built from the whole US stock market**, so they are the **same for every ticker** on a given date. They are not properties of any one stock. Available for `1d` and `1mo` only; other intervals are null. Ken French publishes them about 1.5-2.5 months late, so the latest rows are null, and they are not model inputs (see **Realized, published late**). Values are decimals (the library's percent divided by 100).

| Feature | Type | PIT? | What it is | Easily confused with |
|---|---|---|---|---|
| `Mkt-RF` | Float64 | Realized, published late | Excess return of the whole US market over the risk-free rate (the market factor). | `Returns` (one stock's own return); `Beta_Mkt-RF` (this stock's *sensitivity* to this factor); `Beta_NDX` / `beta` (sensitivity to other benchmarks). |
| `SMB` | Float64 | Realized, published late | "Small minus big": return of small-cap stocks minus large-cap stocks (size factor). | `Beta_SMB` (a stock's exposure to it); `Market_Cap` (a stock's own size). |
| `HML` | Float64 | Realized, published late | "High minus low": return of high book-to-market (value) minus low book-to-market (growth) stocks. | `Beta_HML` (exposure); `Book_to_Market` (a stock's own value measure). |
| `RMW` | Float64 | Realized, published late | "Robust minus weak": return of high-profitability minus low-profitability firms. | `Beta_RMW` (this stock's exposure to RMW, differs per ticker); `Profitability` (a stock's own operating profitability). |
| `CMA` | Float64 | Realized, published late | "Conservative minus aggressive": return of low-investment minus high-investment firms. | `Beta_CMA` (exposure); `Investment` (a stock's own asset growth). |
| `RF` | Float64 | Realized, published late | Risk-free rate (one-month Treasury bill) **for the period**, so the daily file has a daily rate. | `Dividends`/`dividendYield` (unrelated); the rate is *subtracted* in the exposure regression, it is not a stock feature. |
| `Mom` | Float64 | Realized, published late | Momentum factor: return of past winners minus past losers (prior 2-12 month returns). | `Momentum` (a single stock's own 12-1 month return); `Beta_Mom` (exposure). |

---

## 5. Factor exposures (rolling regression betas)

Each stock's excess return `Returns - RF` is regressed on the six factors `Mkt-RF, SMB, HML, RMW, CMA, Mom` over a rolling window. The coefficients are the exposures. They differ per ticker, are estimates (noisy, especially with 36 monthly points), and are null for intervals with no window. They are **Yes (lagged)**: each row reports the regression estimated as of `factor_lag_days` (default 90) earlier, using only published factor data. Because of the lag, the latest rows are filled too.

| Feature | Type | PIT? | What it is | Easily confused with |
|---|---|---|---|---|
| `Alpha` | Float64 | Yes (lagged) | Regression intercept: average per-period return not explained by the six factors. **Per period, not annualized.** | `Returns` (total, not residual); a stock's "alpha" vs a benchmark in other tools is usually annualized. |
| `Beta_Mkt-RF` | Float64 | Yes (lagged) | Sensitivity to the market factor, controlling for the other five factors. 1.0 moves with the market. | `beta` (Yahoo's snapshot, vs the S&P 500 only, no other factors); `Beta_NDX` (vs the Nasdaq-100, raw returns); `Mkt-RF` (the factor itself). |
| `Beta_SMB` | Float64 | Yes (lagged) | Positive: behaves like small caps. Negative: like large caps. | `SMB` (the factor); `Market_Cap` (actual size). |
| `Beta_HML` | Float64 | Yes (lagged) | Positive: behaves like value stocks. Negative: like growth stocks. | `HML` (the factor); `Book_to_Market` (the stock's own ratio). |
| `Beta_RMW` | Float64 | Yes (lagged) | Positive: behaves like high-profitability firms. | `RMW` (the factor, identical across tickers); `Profitability` (the firm's own number). |
| `Beta_CMA` | Float64 | Yes (lagged) | Positive: behaves like conservative-investment firms. | `CMA` (the factor); `Investment` (the firm's own asset growth). |
| `Beta_Mom` | Float64 | Yes (lagged) | Positive: behaves like past winners. | `Mom` (the factor); `Momentum` (the stock's own past return). |

| `ff_resid` | Float64 | Realized, published late | Fama-French residual: `Returns - RF - (Alpha + sum Beta_f * f)`, using each date's own rolling estimates (which include that date). Any interval. Same-day (needs date t's factor returns), so not lagged and not a model input. The two features below are built from it and then lagged. | `Returns` (total); `Alpha` (the average of the residual + alpha, per period). |
| `idio_vol_60d` | Float64 | Yes (lagged) | `1d` only. Annualized 60-day std of `ff_resid`: risk not explained by the six factors. | `Realized_Vol` (total risk). |
| `residual_mom` | Float64 | Yes (lagged) | `1d` only. Residual momentum (Blitz, Huij and Martens 2011): sum of `ff_resid` from t-252 to t-22 divided by their std (a t-stat-like score). Lagged by `factor_lag_days` like the betas. | `Momentum` (total-return momentum, which loads on factor momentum). |

---

## 6. Stock characteristics (what the factors sort on) and quality

Fundamentals come from **annual** statements (Yahoo serves only the last ~4-5 fiscal years, so they are null before that) and become "known" `fundamentals_lag_days` (default 90) after fiscal year-end, so they step once a year. They are null until the first report is public and for tickers Yahoo has no statements for.

| Feature | Type | PIT? | What it is | Easily confused with |
|---|---|---|---|---|
| `Market_Cap` | Float64 | Yes | **Size.** `Close * shares outstanding` on each date (USD), using Yahoo's dated share-count history carried forward. Share counts are restated in split-adjusted units to match `Close` (Yahoo reports them unadjusted, which made pre-split caps wrong by the split ratio). Yahoo's duplicate pre/post-split reports near a split are corrected too. | `marketCap` (Yahoo's snapshot **as of today**, constant on every date). On the latest date they are close; for any historical use, use `Market_Cap`. |
| `log_mcap` | Float64 | Yes | `ln(Market_Cap)`. The size input to cross-sectional z-scores, since raw cap is very skewed. | `Market_Cap` (level); `SMB` (factor). |
| `Book_to_Market` | Float64 | Yes | **Value.** Latest public book equity divided by `Market_Cap` on the date. Higher means cheaper. **Null when book equity is zero or negative** (e.g. SBUX, ORLY, BKNG), as in Fama-French. | `Book_Yield` (snapshot, from `bookValue / price`); `priceToBook` (snapshot, its inverse); `HML` (market-wide factor). The tiny values for mega-caps (e.g. 0.014) are real. |
| `Profitability` | Float64 | Yes | **Profitability (RMW).** `(operating income - interest expense) / book equity`, latest public fiscal year. This is close to Fama-French operating profitability (revenue - COGS - SG&A - interest, over book equity). Null when book equity <= 0. | `returnOnEquity` (snapshot, net income / equity, trailing 12 months); `operatingMargins` (snapshot, operating income / revenue). Can exceed 1 for firms with small equity (Apple is about 1.8). |
| `Investment` | Float64 | Yes | **Investment (CMA).** Year-over-year growth in total assets, latest public fiscal year. Null unless the two balance sheets are consecutive fiscal years. | `revenueGrowth` (snapshot, revenue growth); `CMA` (the factor). |
| `Momentum` | Float64 | Yes | **Momentum.** Return from 12 months ago to 1 month ago (skips the most recent month). Needs a 12-month history (fetched as warm-up). | `Mom` (the market-wide factor); `Returns` (one period); `Beta_Mom` (exposure). |
| `Accruals` | Float64 | Yes | **Quality.** `(net income - operating cash flow) / total assets`, latest public fiscal year. High positive accruals are often a weaker-earnings-quality signal. | `freeCashflow` (snapshot level in USD, not scaled); `profitMargins` (net income / revenue). |

---

## 7. Market risk (computed from price history)

| Feature | Type | PIT? | What it is | Easily confused with |
|---|---|---|---|---|
| `Beta_NDX` | Float64 | Yes | Rolling beta of the stock's `Returns` versus `^NDX` (Nasdaq-100 index) returns: `cov(r, r_ndx) / var(r_ndx)` over the window. Uses raw returns, not excess returns. Null where there is no window for the interval. | `beta` (Yahoo snapshot, S&P 500, ~5 years monthly); `Beta_Mkt-RF` (vs the Fama-French market, with five other factors in the same regression). Three different market betas that will not agree. |
| `Realized_Vol` | Float64 | Yes | Standard deviation of `Returns` over the window, **annualized** by `sqrt(periods per year)` (252 daily, 12 monthly). With the default 60-day window this is the 60-day vol (it replaces the former `vol_60d`). | `vol_20d` / `vol_252d` (fixed daily windows); `idio_vol_60d` (residual risk only); `beta` (a relative measure, not total risk). |

---

## 8. Analyst rating changes (computed from dated Yahoo history)

Counts of analyst rating changes in the **90 calendar days before the date, excluding the date itself** (so a same-day change cannot leak into that row). They are 0, not null, for dates before Yahoo's rating history begins, and only reflect firms Yahoo records.

| Feature | Type | PIT? | What it is | Easily confused with |
|---|---|---|---|---|
| `Upgrades_90d` | Float64 | Yes | Number of rating upgrades in the trailing 90 days. | `EpsRev_upLast30days_*` (counts analysts raising *EPS estimates*, not ratings); `recommendationMean` (a level, not a change). |
| `Downgrades_90d` | Float64 | Yes | Number of rating downgrades in the trailing 90 days. | `EpsRev_downLast30days_*` (estimate cuts, not rating cuts). |
| `Net_Upgrades_90d` | Float64 | Yes | `Upgrades_90d - Downgrades_90d`. A linear combination of the two columns above (fully redundant with them). | `recommendationMean` (snapshot level of the consensus rating). |

---

## 9. Daily returns and momentum (`1d` only; computed from `Adj Close`)

| Feature | Type | PIT? | What it is | Easily confused with |
|---|---|---|---|---|
| `ret_1w` | Float64 | Yes | `P_t / P_{t-5} - 1`. | `Returns` (1 day). |
| `ret_1m` | Float64 | Yes | `P_t / P_{t-21} - 1`. Also the short-term reversal signal (use it with a negative sign; the former `st_reversal_1m` was just `-ret_1m`). | `Momentum` (skips this month). |
| `ret_3m` | Float64 | Yes | `P_t / P_{t-63} - 1`. | n/a |
| `ret_6m` | Float64 | Yes | `P_t / P_{t-126} - 1`. | `mom_6_1` (skips the latest month). |
| `ret_12m` | Float64 | Yes | `P_t / P_{t-252} - 1`, including the latest month. | `Momentum` (12-1, skips the latest month). |
| `mom_6_1` | Float64 | Yes | `P_{t-21} / P_{t-126} - 1`: 6-month return skipping the latest month. | `ret_6m`. |
| `lt_reversal_36_12` | Float64 | Yes | Long-term reversal: `-(P_{t-252} / P_{t-756} - 1)`, minus the return from 3 years ago to 1 year ago. Higher means a bigger past loser. | `Momentum` (opposite sign convention, shorter window). |
| `dist_52w_high` | Float64 | Yes | `P_t / max(P over 252 days) - 1`, <= 0. | `max_drawdown_252d` (worst drop inside the window, not the current one). |
| `dist_52w_low` | Float64 | Yes | `P_t / min(P over 252 days) - 1`, >= 0. | n/a |
| `ma_ratio_50_200` | Float64 | Yes | 50-day over 200-day moving average of `Adj Close`. > 1 means an uptrend. | n/a |
| `rsi_14` | Float64 | Yes | Wilder's 14-day RSI on `Adj Close` changes, 0-100 (50 when the price did not move). | n/a |

---

## 10. Daily risk (`1d` only)

| Feature | Type | PIT? | What it is | Easily confused with |
|---|---|---|---|---|
| `vol_20d` | Float64 | Yes | Std of `Returns` over 20 days, **annualized** (x sqrt 252). Replaces the former per-day `Volatility_20` (which equals `vol_20d / sqrt(252)`). | `Realized_Vol` (beta window, 60 days by default). |
| `vol_252d` | Float64 | Yes | Same over 252 days. | n/a |
| `downside_vol_60d` | Float64 | Yes | Annualized downside semi-deviation: `sqrt(mean(min(r, 0)^2))` over 60 days, x sqrt 252. | Std of only the negative returns (what it used to compute, which understates downside risk). |
| `skew_252d` | Float64 | Yes | Skewness of daily `Returns` over 252 days (population formula). | n/a |
| `var_95_252d` | Float64 | Yes | Historical 1-day 95% VaR: minus the 5th percentile of the last 252 daily returns, reported as a **positive loss** (0.03 = 3%). | `vol_252d`. |
| `max_drawdown_252d` | Float64 | Yes | Worst peak-to-trough decline with **both the peak and the trough inside the last 252 days** (<= 0). | `dist_52w_high` (the current drawdown only). |
| `vol_of_vol` | Float64 | Yes | 60-day std of `vol_20d`. | n/a |

---

## 11. Daily liquidity (`1d` only)

| Feature | Type | PIT? | What it is | Easily confused with |
|---|---|---|---|---|
| `adv_20d` | Float64 | Yes | Mean `Volume` (shares) over 20 days. | `averageVolume` (snapshot). |
| `adv_dollar_20d` | Float64 | Yes | Mean `Dollar_Volume` (USD) over 20 days. | `adv_20d` (shares). |
| `amihud_illiq_60d` | Float64 | Yes | Amihud (2002) illiquidity: mean of `abs(Returns) / Dollar_Volume` x 1e6 over 60 days (at least 30), i.e. price impact per **$1M** traded. Higher means less liquid. | `hl_spread_20d` (a spread estimate). |
| `zero_vol_days_60d` | Float64 | Yes | Days with zero volume in the last 60. | n/a |
| `hl_spread_20d` | Float64 | Yes | Corwin-Schultz (2012) bid-ask spread estimated from two-day high/low ranges, negative estimates set to 0, averaged over 20 days (at least 10). Decimal of price. | `amihud_illiq_60d`. |
| `turnover_20d` | Float64 | Yes | Mean `Dollar_Volume / Market_Cap` over 20 days (fraction of shares traded per day). | `adv_dollar_20d` (not scaled by size). |

---

## 12. Cross-sectional transforms (per Interval and Date)

Computed for every feature in `DataLoader.CS_BASE`: `Momentum`, `mom_6_1`, `residual_mom`, `ret_1m`, `lt_reversal_36_12`, `Realized_Vol`, `idio_vol_60d`, `Beta_NDX`, `log_mcap`, `Book_to_Market`, `Profitability`, `Investment`, `Accruals`, `amihud_illiq_60d`, `Net_Upgrades_90d` and `dist_52w_high`. The cross-section is every ticker on that date, or only index members when `In_Index` exists. Use **one** of the three versions per feature in a model. `feature_columns(panel, cs="z" | "rank" | "sector_z" | "raw")` does this for you.

| Feature | Type | PIT? | What it is | Easily confused with |
|---|---|---|---|---|
| `<feature>_z` | Float64 | Same as the feature | Winsorized at the `winsor` / `1 - winsor` quantiles (default 1%) per date, then standardized to mean 0, std 1 per date. | The raw feature (not comparable across dates). |
| `<feature>_rank` | Float64 | Same as the feature | Percentile rank per date, `rank / count`, in (0, 1]. | `_z` (same ordering, uniform rather than normal-ish). |
| `<feature>_sector_z` | Float64 | Same as the feature | `_z` computed within (date, `sector`). Null for an unknown sector and for single-name sectors. Uses today's `sector` label (snapshot, slow-changing). | `_z` (whole cross-section). |

---

## 13. Composite style scores

The mean of signed `_z` scores. Inputs that are null are skipped. These are linear combinations of section 12 columns, so `feature_columns` leaves them out unless `include_composites=True`.

| Feature | Type | PIT? | What it is | Easily confused with |
|---|---|---|---|---|
| `momentum_score` | Float64 | Yes (lagged) | Mean of `Momentum_z` and `residual_mom_z`. | `Mom` (factor). |
| `quality_score` | Float64 | Yes | Mean of `Profitability_z`, `-Accruals_z` and `-Investment_z`. | n/a |
| `lowvol_score` | Float64 | Yes (lagged) | Mean of `-Realized_Vol_z`, `-idio_vol_60d_z` and `-Beta_NDX_z`. | n/a |
| `alpha_score` | Float64 | Yes (lagged) | Mean of `momentum_score`, `Book_to_Market_z` (value), `quality_score` and `lowvol_score`. The former `value_score` and `reversal_score` were exact copies of `Book_to_Market_z` and `-ret_1m_z` and were removed. | n/a |

---

## 14. Targets (`1d` only; LOOK AHEAD, never use as inputs)

| Feature | Type | PIT? | What it is | Easily confused with |
|---|---|---|---|---|
| `fwd_ret_1m` | Float64 | **No (future)** | `P_{t+21} / P_t - 1` of `Adj Close`: total return over the next 21 trading days. Null for the last 21 days of the panel. | `ret_1m` (past). |
| `fwd_vol_1m` | Float64 | **No (future)** | Annualized std of daily returns t+1 .. t+21. | `vol_20d` (past). |
| `fwd_ret_3m` | Float64 | **No (future)** | Same over 63 trading days. | `ret_3m`. |
| `fwd_vol_3m` | Float64 | **No (future)** | Same over 63 trading days. | n/a |
| `fwd_ret_1m_rank` | Float64 | **No (future)** | Percentile rank of `fwd_ret_1m` per date (members only when `In_Index` exists). | n/a |
| `fwd_ret_3m_rank` | Float64 | **No (future)** | Same for `fwd_ret_3m`. | n/a |

---

## 15. Yahoo snapshot: size, value, quality, liquidity (from `Ticker.info`)

**All Snapshot (not point-in-time).** One value per ticker, fetched on the day you run the loader and repeated on every date. Column names are Yahoo's own field names, so they look different from the computed features above on purpose. Units are noted where Yahoo does not use decimals.

| Feature | Type | PIT? | What it is | Easily confused with |
|---|---|---|---|---|
| `marketCap` | Float64 | Snapshot | Current market capitalization (USD), as of the run date. | `Market_Cap` (dated, computed from `Close` and share history). Same concept, different time behavior. |
| `enterpriseValue` | Float64 | Snapshot | Market cap plus debt minus cash (USD). | `marketCap` (excludes debt and cash); `enterpriseToRevenue` / `enterpriseToEbitda` (EV as a ratio). |
| `floatShares` | Float64 | Snapshot | Shares available to trade publicly (excludes insider and strategic holdings). | `sharesOutstanding` (all shares). Float is the denominator of `shortPercentOfFloat`. |
| `sharesOutstanding` | Float64 | Snapshot | Total shares outstanding today. | `floatShares`; the dated share history used inside `Market_Cap`. |
| `trailingPE` | Float64 | Snapshot | Price divided by trailing 12-month EPS. **Null when EPS is negative.** | `forwardPE` (uses estimated future EPS); `Earnings_Yield` (the inverse, defined for negative earnings too). |
| `forwardPE` | Float64 | Snapshot | Price divided by next-year consensus EPS. | `trailingPE` (uses past EPS). |
| `priceToBook` | Float64 | Snapshot | Price divided by book value per share. | `Book_to_Market` (its time-varying, firm-level inverse, using annual equity); `Book_Yield` (snapshot inverse). |
| `priceToSalesTrailing12Months` | Float64 | Snapshot | Market cap divided by trailing 12-month revenue. | `enterpriseToRevenue` (uses EV, not market cap). |
| `enterpriseToEbitda` | Float64 | Snapshot | Enterprise value divided by EBITDA. | `trailingPE` (price-based, ignores debt). |
| `enterpriseToRevenue` | Float64 | Snapshot | Enterprise value divided by revenue. | `priceToSalesTrailing12Months` (market cap based). |
| `dividendYield` | Float64 | Snapshot | Annual dividend divided by price, **in percent** (0.3 means 0.3%, not 30%). | `Dividends` (dated cash per share). Not comparable with decimal-valued features without dividing by 100. |
| `beta` | Float64 | Snapshot | Yahoo's beta versus the **S&P 500**, estimated from ~5 years of monthly returns. | `Beta_NDX` (own rolling, Nasdaq-100, daily); `Beta_Mkt-RF` (factor-controlled). Three different betas. |
| `returnOnEquity` | Float64 | Snapshot | Trailing 12-month net income / equity (decimal, 1.4 means 140%). | `Profitability` (operating income / equity, annual, dated); `returnOnAssets`. |
| `returnOnAssets` | Float64 | Snapshot | Trailing 12-month net income / total assets. | `returnOnEquity`; `Accruals` (a different ratio over the same assets). |
| `grossMargins` | Float64 | Snapshot | Gross profit / revenue. | `operatingMargins`, `profitMargins` (lower down the income statement). |
| `operatingMargins` | Float64 | Snapshot | Operating income / revenue. | `Profitability` (operating income / *equity*, not revenue). |
| `profitMargins` | Float64 | Snapshot | Net income / revenue. | `grossMargins`, `operatingMargins`. |
| `debtToEquity` | Float64 | Snapshot | Total debt / equity, **in percent** (84 means 0.84x). | `currentRatio` (liquidity, not leverage). |
| `currentRatio` | Float64 | Snapshot | Current assets / current liabilities (a ratio, not a percent). | `debtToEquity` (leverage). |
| `freeCashflow` | Float64 | Snapshot | Trailing free cash flow in USD (an absolute level). | `Accruals` (a scaled, dated ratio); `profitMargins`. |
| `revenueGrowth` | Float64 | Snapshot | Year-over-year growth of the most recent quarter's revenue. | `Investment` (asset growth); `RevEst_growth_*` (forecast growth). |
| `earningsGrowth` | Float64 | Snapshot | Year-over-year growth of the most recent quarter's earnings. | `EpsEst_growth_*` (forecast); `GrowthEst_stockTrend_*`. |
| `recommendationMean` | Float64 | Snapshot | Mean analyst rating from 1 (strong buy) to 5 (sell). **Lower is more bullish.** | `Net_Upgrades_90d` (a dated count of changes, higher is more bullish). |
| `targetMeanPrice` | Float64 | Snapshot | Mean analyst price target (USD). | `Close` (the actual price). |
| `averageVolume` | Float64 | Snapshot | Average daily volume over about three months (shares). | `averageDailyVolume10Day` (shorter window); `Volume` (dated, actual). |
| `averageDailyVolume10Day` | Float64 | Snapshot | Average daily volume over the last 10 days (shares). | `averageVolume` (longer window). |
| `shortPercentOfFloat` | Float64 | Snapshot | Shares sold short / `floatShares` (decimal, 0.01 means 1%). | `shortRatio` (days to cover, a different unit). |
| `shortRatio` | Float64 | Snapshot | Days to cover: shares short / average daily volume. | `shortPercentOfFloat` (a share of float, not days). |
| `heldPercentInstitutions` | Float64 | Snapshot | Fraction of shares held by institutions. | `heldPercentInsiders`. |
| `heldPercentInsiders` | Float64 | Snapshot | Fraction of shares held by insiders. | `heldPercentInstitutions`; `floatShares` (excludes insider holdings). |
| `sector` | String | Snapshot | Yahoo's sector label (e.g. `Technology`). Slow-changing; reasonable to treat as constant. | GICS sectors (Yahoo's taxonomy is Morningstar-based and can differ). |
| `industry` | String | Snapshot | Yahoo's industry label, finer than `sector` (e.g. `Consumer Electronics`). | `sector` (coarser). |
| `Earnings_Yield` | Float64 | Snapshot | `trailingEps / currentPrice` from `info`. Unlike P/E it stays defined (negative) when earnings are negative. | `trailingPE` (about its inverse, but null for negative earnings). |
| `Book_Yield` | Float64 | Snapshot | `bookValue / currentPrice` from `info`. | `Book_to_Market` (dated, from annual equity and `Market_Cap`); `priceToBook` (its inverse). |

---

## 16. Yahoo snapshot: analyst estimates (from `Ticker` estimate tables)

**All Snapshot (not point-in-time).** Column names follow `{Table}_{field}_{period}`.

Period codes: `0q` = current quarter, `p1q` = next quarter, `0y` = current fiscal year, `p1y` = next fiscal year (`p` stands for the `+` in Yahoo's `+1q` / `+1y`).

| Feature | Type | PIT? | What it is | Easily confused with |
|---|---|---|---|---|
| `GrowthEst_stockTrend_0q` | Float64 | Snapshot | Analysts' expected earnings growth for this stock, current quarter (decimal). | `earningsGrowth` (realized last-quarter growth); `EpsEst_growth_0q` (growth implied by the EPS estimate vs year-ago). |
| `GrowthEst_stockTrend_p1q` | Float64 | Snapshot | Same, next quarter. | Same as above. |
| `GrowthEst_stockTrend_0y` | Float64 | Snapshot | Same, current fiscal year. | Same as above. |
| `GrowthEst_stockTrend_p1y` | Float64 | Snapshot | Same, next fiscal year. | Same as above. |
| `EpsEst_avg_0q` | Float64 | Snapshot | Consensus mean EPS estimate (USD per share), current quarter. | `trailingEps` (actual, not exposed as a feature); `EpsTrend_*` (change in this estimate). |
| `EpsEst_avg_p1q` | Float64 | Snapshot | Same, next quarter. | Same as above. |
| `EpsEst_avg_0y` | Float64 | Snapshot | Same, current fiscal year. | Same as above. |
| `EpsEst_avg_p1y` | Float64 | Snapshot | Same, next fiscal year. | Same as above. |
| `EpsEst_numberOfAnalysts_0q` | Float64 | Snapshot | Number of analysts contributing to the EPS estimate, current quarter (a count stored as float). | `EpsRev_*` (analysts that *changed* their estimate). |
| `EpsEst_numberOfAnalysts_p1q` | Float64 | Snapshot | Same, next quarter. | Same as above. |
| `EpsEst_numberOfAnalysts_0y` | Float64 | Snapshot | Same, current fiscal year. | Same as above. |
| `EpsEst_numberOfAnalysts_p1y` | Float64 | Snapshot | Same, next fiscal year. | Same as above. |
| `EpsEst_growth_0q` | Float64 | Snapshot | Expected EPS growth versus the same quarter last year (decimal). | `GrowthEst_stockTrend_0q` (Yahoo's separate growth estimate, can differ slightly). |
| `EpsEst_growth_p1q` | Float64 | Snapshot | Same, next quarter. | Same as above. |
| `EpsEst_growth_0y` | Float64 | Snapshot | Expected EPS growth versus last fiscal year. | Same as above. |
| `EpsEst_growth_p1y` | Float64 | Snapshot | Same, next fiscal year. | Same as above. |
| `RevEst_avg_0q` | Float64 | Snapshot | Consensus mean revenue estimate (USD), current quarter. | `priceToSalesTrailing12Months` (uses actual trailing revenue). |
| `RevEst_avg_p1q` | Float64 | Snapshot | Same, next quarter. | Same as above. |
| `RevEst_avg_0y` | Float64 | Snapshot | Same, current fiscal year. | Same as above. |
| `RevEst_avg_p1y` | Float64 | Snapshot | Same, next fiscal year. | Same as above. |
| `RevEst_growth_0q` | Float64 | Snapshot | Expected revenue growth versus the same quarter last year (decimal). | `revenueGrowth` (realized, last quarter). |
| `RevEst_growth_p1q` | Float64 | Snapshot | Same, next quarter. | Same as above. |
| `RevEst_growth_0y` | Float64 | Snapshot | Expected revenue growth versus last fiscal year. | Same as above. |
| `RevEst_growth_p1y` | Float64 | Snapshot | Same, next fiscal year. | Same as above. |
| `EpsRev_upLast7days_0y` | Float64 | Snapshot | Analysts who **raised** their current-year EPS estimate in the last 7 days (a count). | `Upgrades_90d` (counts *rating* upgrades, not estimate revisions, over 90 days, and is dated). |
| `EpsRev_upLast7days_p1y` | Float64 | Snapshot | Same, next-year estimate. | Same as above. |
| `EpsRev_upLast30days_0y` | Float64 | Snapshot | Analysts who raised the current-year EPS estimate in the last 30 days. | Same as above. |
| `EpsRev_upLast30days_p1y` | Float64 | Snapshot | Same, next-year estimate. | Same as above. |
| `EpsRev_downLast30days_0y` | Float64 | Snapshot | Analysts who **cut** the current-year EPS estimate in the last 30 days. | `Downgrades_90d` (rating downgrades). |
| `EpsRev_downLast30days_p1y` | Float64 | Snapshot | Same, next-year estimate. | Same as above. |
| `EpsRev_downLast7Days_0y` | Float64 | Snapshot | Analysts who cut the current-year EPS estimate in the last 7 days. | Same as above. (Yahoo capitalizes `Days` here.) |
| `EpsRev_downLast7Days_p1y` | Float64 | Snapshot | Same, next-year estimate. | Same as above. |
| `EpsTrend_30d_0y` | Float64 | Snapshot | Change in consensus current-year EPS now versus 30 days ago, `(now - then) / abs(then)` (decimal). Dividing by `abs` keeps the sign meaningful when EPS is negative. Positive means estimates are rising. | `EpsRev_*` (counts of analysts, not size of the change). |
| `EpsTrend_30d_p1y` | Float64 | Snapshot | Same, next-year EPS. | Same as above. |
| `EpsTrend_90d_0y` | Float64 | Snapshot | Percent change in consensus current-year EPS versus 90 days ago. | `EpsTrend_30d_*` (shorter horizon). |
| `EpsTrend_90d_p1y` | Float64 | Snapshot | Same, next-year EPS. | Same as above. |

---

## Quick guide: which columns to use

| If you want... | Use | Avoid for history |
|---|---|---|
| A historical feature set with no look-ahead | `feature_columns(panel)`: sections 2-13 (all **Yes** or **Yes (lagged)**) | Sections 14-16 and the **Realized, published late** columns |
| Model targets | `target_columns(panel)` (section 14) | Never as inputs |
| Sector or industry neutralization | `sector`, `industry` | n/a (labels change slowly) |
| Current screens / today's cross-section | Sections 15-16 | n/a |
| Size / value / momentum / profitability / investment per stock | `Market_Cap`, `Book_to_Market`, `Momentum`, `Profitability`, `Investment` | `marketCap`, `priceToBook`, `returnOnEquity` |
| How a stock responds to a factor | `Beta_*`, `Alpha` | The bare factor columns (`SMB`, `RMW`, ...), which are market-wide |
| Market risk of a stock | `Beta_NDX`, `Realized_Vol`, `idio_vol_60d` | `beta` (snapshot, S&P 500) |

**Redundant columns to be aware of:** `Net_Upgrades_90d` = `Upgrades_90d` - `Downgrades_90d`; `Earnings_Yield` and `Book_Yield` are near-inverses of `trailingPE` and `priceToBook`; the seven Fama-French factor columns are identical across tickers; `Close` and `Adj Close` are identical until the first dividend. The three versions of each cross-sectional feature (`_z`, `_rank`, `_sector_z`) carry the same signal. Use one.

### Removed duplicates

The former `features.py` recomputed several loader columns under new names. Each is now computed once:

| Removed | Kept | Relationship |
|---|---|---|
| mom_12_1 | `Momentum` | Identical (12-1 momentum). |
| vol_60d | `Realized_Vol` | Identical with the default 60-day window. |
| Volatility_20 | `vol_20d` | `Volatility_20 = vol_20d / sqrt(252)`. |
| st_reversal_1m | `ret_1m` | `st_reversal_1m = -ret_1m`. |
| alpha_ff | `Alpha` | `alpha_ff = 252 * Alpha`. |
| `beta_ndx`, `net_upgrades_90d` | `Beta_NDX`, `Net_Upgrades_90d` | Renamed copies. |
| `value_score`, `reversal_score` | `Book_to_Market_z`, `ret_1m_z` | Single-input composites equal to a z-score (reversal with the sign flipped). |

---

## Appendix: what is in `cache/panel.parquet`

`build_dataset.py` writes this file. It holds `DataLoader.PANEL_PROPERTIES` (every point-in-time column plus `sector` / `industry`, no Yahoo snapshot fields from sections 15-16 other than those two) for every ticker that was a Nasdaq-100 member in any quarter of the period, with `index_weights` from the N-PORT holdings.

**Current file** (built with the defaults `--start 2024-01-01 --end 2026-06-30`):

| | |
|---|---|
| Shape | 66,032 rows × 129 columns |
| Dates | 2024-01-02 to 2026-06-29 (624 trading days), `Interval = 1d` only |
| Tickers | 106 in total; 91-94 index members on any one date (a few current/past members have no Yahoo price history) |
| Member rows | 58,094 (`In_Index = True`) |
| Sectors | 11 Yahoo sectors; Technology is about 43% of member rows; Financial Services, Real Estate and Basic Materials have one member each |

Every column below is defined in sections 1-14 above. The tables add each column's **role** in a portfolio model and its **coverage and range in this file**. Statistics are over member rows only (`In_Index = True`); 1% / Median / 99% are quantiles across all member rows and dates. Rerun `python data/build_dataset.py` after changing the loader, and these numbers may shift.

### Keys and universe

Identify the row and the investable set. Filter on `In_Index`; use `Weight` as the benchmark.

| Column | Non-null | 1% | Median | 99% | Notes |
|---|---|---|---|---|---|
| Date | 100.0% | 2024-01-02 | | 2026-06-29 | 624 trading days. |
| Ticker | 100.0% | | | | 106 tickers were members at some point; 91-94 on any one date. |
| Interval | 100.0% | | | | Always `1d`. |
| Weight | 100.0% | 0.00107 | 0.0046 | 0.0869 | Median member weight about 0.5%, largest about 9%. |
| In_Index | 100.0% | | | | True on 58,094 rows; the other 7,938 rows are tickers outside the index that quarter. |

### Model inputs X: `feature_columns(panel)` (36 columns)

The default point-in-time input set (one `_z` version of each cross-sectional feature plus the unscaled daily features). Unscaled columns (`adv_20d`, `adv_dollar_20d`, volatilities, ...) are not standardized per date, so scale them yourself (fit on training dates only) or swap in a cross-sectional version.

| Column | Non-null | 1% | Median | 99% | Notes |
|---|---|---|---|---|---|
| Alpha | 99.9% | -0.00661 | -6.62e-05 | 0.00776 |  |
| ret_1w | 100.0% | -0.146 | 0.00206 | 0.167 |  |
| ret_3m | 99.9% | -0.388 | 0.0285 | 0.784 |  |
| ret_6m | 99.9% | -0.487 | 0.0547 | 1.49 |  |
| ret_12m | 99.8% | -0.512 | 0.138 | 3.58 |  |
| dist_52w_low | 99.8% | 0 | 0.309 | 4.42 |  |
| ma_ratio_50_200 | 99.9% | 0.684 | 1.03 | 1.54 |  |
| rsi_14 | 100.0% | 23.5 | 51.2 | 79.4 |  |
| vol_20d | 100.0% | 0.115 | 0.297 | 1.08 |  |
| vol_252d | 99.8% | 0.157 | 0.322 | 0.794 |  |
| downside_vol_60d | 99.9% | 0.0807 | 0.211 | 0.664 |  |
| skew_252d | 99.8% | -3.93 | 0.0216 | 3.6 |  |
| var_95_252d | 99.8% | 0.0141 | 0.0288 | 0.0715 |  |
| max_drawdown_252d | 99.8% | -0.649 | -0.256 | -0.085 |  |
| vol_of_vol | 99.9% | 0.0164 | 0.0703 | 0.348 |  |
| adv_20d | 100.0% | 4.39e+05 | 4.60e+06 | 1.61e+08 |  |
| adv_dollar_20d | 100.0% | 1.06e+08 | 6.27e+08 | 3.23e+10 |  |
| zero_vol_days_60d | 99.9% | 0 | 0 | 0 | **Always 0 for this universe** (every name trades daily). Carries no information here; consider dropping it from X. |
| hl_spread_20d | 100.0% | 0.00198 | 0.00545 | 0.0167 |  |
| turnover_20d | 100.0% | 0.00213 | 0.00744 | 0.0428 |  |
| Momentum_z | 99.8% | -1.63 | -0.193 | 4.37 |  |
| mom_6_1_z | 99.9% | -2.2 | -0.109 | 3.26 |  |
| residual_mom_z | 99.4% | -2.34 | 0.00799 | 2.15 |  |
| ret_1m_z | 100.0% | -2.33 | -0.0543 | 2.78 |  |
| lt_reversal_36_12_z | 97.4% | -4.48 | 0.206 | 1.87 | Same coverage as `lt_reversal_36_12`. |
| Realized_Vol_z | 99.9% | -1.36 | -0.221 | 2.87 |  |
| idio_vol_60d_z | 99.9% | -1.32 | -0.259 | 3.16 |  |
| Beta_NDX_z | 99.9% | -1.72 | -0.151 | 2.48 |  |
| log_mcap_z | 100.0% | -1.41 | -0.231 | 3.02 |  |
| Book_to_Market_z | 96.9% | -0.939 | -0.381 | 3.75 |  |
| Profitability_z | 96.9% | -1.22 | -0.204 | 5.23 |  |
| Investment_z | 86.2% | -2.23 | -0.232 | 4.56 | Same coverage as `Investment`. |
| Accruals_z | 97.9% | -3.73 | 0.178 | 2.08 |  |
| amihud_illiq_60d_z | 100.0% | -1.46 | -0.134 | 2.99 |  |
| Net_Upgrades_90d_z | 100.0% | -3.04 | 0.0193 | 2.54 |  |
| dist_52w_high_z | 99.8% | -3.01 | 0.267 | 1.29 |  |

### Alternative cross-sectional versions (32 columns)

Same signals as the `_z` inputs. Select with `feature_columns(panel, cs="rank")` or `cs="sector_z"`; never mix versions of one feature. `_sector_z` coverage is about 3 points lower because Basic Materials, Financial Services, Real Estate have a single member, so their `_sector_z` is null.

| Column | Non-null | 1% | Median | 99% | Notes |
|---|---|---|---|---|---|
| Momentum_rank | 99.8% | 0.011 | 0.505 | 1 |  |
| mom_6_1_rank | 99.9% | 0.011 | 0.505 | 1 |  |
| residual_mom_rank | 99.4% | 0.0111 | 0.505 | 1 |  |
| ret_1m_rank | 100.0% | 0.011 | 0.505 | 1 |  |
| lt_reversal_36_12_rank | 97.4% | 0.0114 | 0.506 | 1 |  |
| Realized_Vol_rank | 99.9% | 0.011 | 0.505 | 1 |  |
| idio_vol_60d_rank | 99.9% | 0.011 | 0.505 | 1 |  |
| Beta_NDX_rank | 99.9% | 0.011 | 0.505 | 1 |  |
| log_mcap_rank | 100.0% | 0.011 | 0.505 | 1 |  |
| Book_to_Market_rank | 96.9% | 0.0115 | 0.506 | 1 |  |
| Profitability_rank | 96.9% | 0.0115 | 0.506 | 1 |  |
| Investment_rank | 86.2% | 0.0135 | 0.506 | 1 |  |
| Accruals_rank | 97.9% | 0.0112 | 0.505 | 1 |  |
| amihud_illiq_60d_rank | 100.0% | 0.011 | 0.505 | 1 |  |
| Net_Upgrades_90d_rank | 100.0% | 0.0161 | 0.479 | 0.995 | Many ties (mostly 0), so the median is below 0.5. |
| dist_52w_high_rank | 99.8% | 0.011 | 0.505 | 0.989 |  |
| Momentum_sector_z | 96.7% | -1.64 | -0.195 | 3.21 |  |
| mom_6_1_sector_z | 96.8% | -1.98 | -0.116 | 2.7 |  |
| residual_mom_sector_z | 96.3% | -2.2 | 0.018 | 2.09 |  |
| ret_1m_sector_z | 96.9% | -2.18 | -0.0317 | 2.36 |  |
| lt_reversal_36_12_sector_z | 94.2% | -3.24 | 0.242 | 1.61 |  |
| Realized_Vol_sector_z | 96.8% | -1.62 | -0.225 | 2.5 |  |
| idio_vol_60d_sector_z | 96.8% | -1.46 | -0.233 | 2.65 |  |
| Beta_NDX_sector_z | 96.8% | -1.84 | -0.121 | 2.29 |  |
| log_mcap_sector_z | 96.9% | -1.49 | -0.186 | 2.68 |  |
| Book_to_Market_sector_z | 93.8% | -1.41 | -0.279 | 2.96 |  |
| Profitability_sector_z | 93.8% | -1.76 | -0.278 | 3.15 |  |
| Investment_sector_z | 83.3% | -1.96 | -0.22 | 3.42 |  |
| Accruals_sector_z | 94.7% | -3.15 | 0.168 | 1.84 |  |
| amihud_illiq_60d_sector_z | 96.9% | -1.67 | -0.118 | 3 |  |
| Net_Upgrades_90d_sector_z | 95.2% | -2.59 | 0 | 2.42 |  |
| dist_52w_high_sector_z | 96.7% | -2.57 | 0.244 | 1.46 |  |

### Raw cross-sectional bases (16 columns)

The unscaled values behind the `_z` columns. In X only with `cs="raw"`. Point-in-time and useful for constraints and inspection (e.g. a `Beta_NDX` or liquidity limit in the MIQP).

| Column | Non-null | 1% | Median | 99% | Notes |
|---|---|---|---|---|---|
| Momentum | 99.8% | -0.5 | 0.132 | 3.22 |  |
| mom_6_1 | 99.9% | -0.453 | 0.0474 | 1.16 |  |
| residual_mom | 99.4% | -20.3 | -1.17 | 16.3 | A t-stat-like score, not a return. |
| ret_1m | 100.0% | -0.266 | 0.00723 | 0.4 |  |
| lt_reversal_36_12 | 97.4% | -7.58 | -0.226 | 0.614 | Null for names with under 3 years of history. |
| Realized_Vol | 99.9% | 0.14 | 0.316 | 0.92 |  |
| idio_vol_60d | 99.9% | 0.106 | 0.226 | 0.687 |  |
| Beta_NDX | 99.9% | -0.36 | 0.722 | 2.61 |  |
| log_mcap | 100.0% | 23.6 | 25.1 | 29 |  |
| Book_to_Market | 96.9% | 0.00687 | 0.11 | 1.17 | Null for negative-equity firms. |
| Profitability | 96.9% | -0.428 | 0.24 | 5.41 | Null for negative-equity firms. Heavy right tail (small equity). |
| Investment | 86.2% | -0.287 | 0.0802 | 1.32 | Lowest coverage of the fundamentals: needs two consecutive annual balance sheets. First value 2024-01-29. |
| Accruals | 97.9% | -0.33 | -0.0437 | 0.117 |  |
| amihud_illiq_60d | 100.0% | 6.75e-07 | 2.31e-05 | 1.97e-04 |  |
| Net_Upgrades_90d | 100.0% | -5 | 0 | 4 |  |
| dist_52w_high | 99.8% | -0.611 | -0.118 | 0 |  |

### Composite scores (4 columns)

Averages of the `_z` inputs. In X only with `include_composites=True`; `alpha_score` is a ready-made expected-return proxy for the MIQP.

| Column | Non-null | 1% | Median | 99% | Notes |
|---|---|---|---|---|---|
| momentum_score | 99.8% | -1.54 | -0.0696 | 2.7 |  |
| quality_score | 100.0% | -1.67 | -0.0161 | 1.95 |  |
| lowvol_score | 99.9% | -2.43 | 0.164 | 1.25 |  |
| alpha_score | 100.0% | -0.891 | -0.0109 | 0.955 |  |

### Targets y: `target_columns(panel)` (6 columns)

**Future data.** Labels for training and realized outcomes for evaluation only. Drop rows with null targets; leave a 21-day (`_1m`) or 63-day (`_3m`) gap between training and test dates.

| Column | Non-null | 1% | Median | 99% | Notes |
|---|---|---|---|---|---|
| fwd_ret_1m | 96.6% | -0.269 | 0.00622 | 0.403 | Last value 2026-05-28 (needs 21 future days). |
| fwd_vol_1m | 96.6% | 0.118 | 0.301 | 1.07 | Last value 2026-05-28. |
| fwd_ret_3m | 89.8% | -0.402 | 0.0179 | 0.755 | Last value 2026-03-27 (needs 63 future days). |
| fwd_vol_3m | 89.7% | 0.145 | 0.322 | 0.906 | Last value 2026-03-27. |
| fwd_ret_1m_rank | 96.6% | 0.011 | 0.505 | 1 |  |
| fwd_ret_3m_rank | 89.8% | 0.011 | 0.505 | 1 |  |

### Risk-model and graph inputs

Not in X. `Returns` feeds `returns_matrix` / `shrunk_covariance` and past-correlation graph edges; `Beta_*` and `idio_vol_60d` feed `factor_covariance`; `sector` / `industry` are for sector caps, neutralization and graph edges. The factor columns and `ff_resid` are same-day values published about 2 months late: use them only as of `t - factor_lag_days`.

| Column | Non-null | 1% | Median | 99% | Notes |
|---|---|---|---|---|---|
| Returns | 100.0% | -0.0721 | 6.76e-04 | 0.0725 |  |
| Log_Returns | 100.0% | -0.0748 | 6.76e-04 | 0.07 |  |
| Mkt-RF | 100.0% | -0.0278 | 9.00e-04 | 0.0238 |  |
| SMB | 100.0% | -0.0148 | -6.00e-04 | 0.019 |  |
| HML | 100.0% | -0.0164 | 0 | 0.0201 |  |
| RMW | 100.0% | -0.0149 | -5.00e-04 | 0.0149 |  |
| CMA | 100.0% | -0.0119 | -1.00e-04 | 0.0112 |  |
| RF | 100.0% | 1.00e-04 | 2.00e-04 | 2.00e-04 | Daily rate (about 0.02% a day). |
| Mom | 100.0% | -0.028 | 0.0012 | 0.0223 |  |
| Beta_Mkt-RF | 99.9% | -0.293 | 1.03 | 2.89 |  |
| Beta_SMB | 99.9% | -1.61 | -0.0407 | 1.45 |  |
| Beta_HML | 99.9% | -2.01 | -0.0424 | 1.56 |  |
| Beta_RMW | 99.9% | -3.16 | -0.1 | 1.58 |  |
| Beta_CMA | 99.9% | -3.38 | 0.102 | 3.02 |  |
| Beta_Mom | 99.9% | -1.86 | -0.0902 | 1.88 |  |
| Beta_NDX_z | 99.9% | -1.72 | -0.151 | 2.48 |  |
| Beta_NDX_rank | 99.9% | 0.011 | 0.505 | 1 |  |
| Beta_NDX_sector_z | 96.8% | -1.84 | -0.121 | 2.29 |  |
| ff_resid | 99.9% | -0.0497 | -1.81e-04 | 0.0505 |  |
| sector | 100.0% | 11 values |  |  |  |
| industry | 100.0% | 44 values |  |  |  |

### Inspection only

Raw prices, levels and counts. Not model inputs (not scaled across stocks or redundant with an input).

| Column | Non-null | 1% | Median | 99% | Notes |
|---|---|---|---|---|---|
| Open | 100.0% | 25 | 166 | 1.61e+03 |  |
| High | 100.0% | 25.3 | 168 | 1.63e+03 |  |
| Low | 100.0% | 24.7 | 163 | 1.58e+03 |  |
| Close | 100.0% | 25 | 166 | 1.61e+03 |  |
| Adj Close | 100.0% | 24.2 | 162 | 1.6e+03 |  |
| Volume | 100.0% | 3.62e+05 | 4.33e+06 | 1.65e+08 |  |
| Dividends | 100.0% | 0 | 0 | 0 | Almost always 0 (paid a few days a year). |
| Stock Splits | 100.0% | 0 | 0 | 0 | Almost always 0. |
| Dollar_Volume | 100.0% | 9.25e+07 | 6.03e+08 | 3.19e+10 |  |
| Market_Cap | 100.0% | 1.80e+10 | 7.86e+10 | 3.79e+12 |  |
| Upgrades_90d | 100.0% | 0 | 0 | 4 |  |
| Downgrades_90d | 100.0% | 0 | 0 | 5 |  |

