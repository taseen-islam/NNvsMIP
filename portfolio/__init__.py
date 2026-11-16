"""Portfolio returns, risk, exposures and plots for panels like data/cache/panel.parquet.

    import polars as pl
    from portfolio import backtest, index_portfolio, top_n, summary
    from portfolio import plotting as pp

    panel = pl.read_parquet("data/cache/panel.parquet")
    bench = backtest(panel, index_portfolio(panel), name="Nasdaq-100")
    mom = backtest(panel, top_n(panel, "Momentum_z", 20), name="Top-20 momentum")
    summary([mom], benchmark=bench)
    pp.plot_tearsheet([mom], benchmark=bench)

Modules:
    construction     holdings tables: rebalance dates, equal / index / top-N weights
    backtest         daily portfolio returns over time (drift, rebalancing, costs)
    metrics          realized return, risk, risk-adjusted and relative measures
    characteristics  factor exposures, liquidity, sectors, concentration over time
    objectives       ex-ante optimizer inputs (mu, Sigma, betas, liquidity) and
                     objective terms for the future MIQP / GNN optimizers
    plotting         matplotlib charts of all of the above
"""

from .backtest import Backtest, backtest
from .characteristics import (
    active_weights,
    concentration,
    exposures,
    factor_exposures,
    liquidity,
    sector_weights,
)
from .construction import (
    as_holdings,
    equal_weight,
    equal_weight_index,
    index_portfolio,
    normalize,
    rebalance_dates,
    top_n,
    trading_dates,
)
from .metrics import (
    correlation_matrix,
    period_returns,
    rolling_metrics,
    rolling_relative,
    summary,
)

__all__ = [
    "Backtest", "backtest",
    "active_weights", "concentration", "exposures", "factor_exposures", "liquidity", "sector_weights",
    "as_holdings", "equal_weight", "equal_weight_index", "index_portfolio", "normalize",
    "rebalance_dates", "top_n", "trading_dates",
    "correlation_matrix", "period_returns", "rolling_metrics", "rolling_relative", "summary",
]  # fmt: skip
