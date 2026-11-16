"""Build the Nasdaq-100 feature panel and save it to data/cache/panel.parquet.

    python data/build_dataset.py --start 2020-01-01 --end 2025-12-31 [--equal-weight] [--limit 15]

--equal-weight  use membership only (no SEC_USER_AGENT needed); Weight = 1/N.
--limit N       only the first N tickers (quick smoke test).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from dataloader import DataLoader, DataLoaderConfig  # noqa: E402
from nasdaq import NasdaqHoldings  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default="2026-06-30")
    ap.add_argument("--equal-weight", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", default=str(HERE / "cache" / "panel.parquet"))
    a = ap.parse_args()

    holdings = NasdaqHoldings().get_holdings(
        a.start, a.end, weight_source="equal" if a.equal_weight else "nport"
    )
    tickers = holdings.tickers()[: a.limit]
    print(f"{len(tickers)} tickers over {len(holdings.weights)} quarters")

    # The loader fetches the warm-up history (up to ~3y) itself and trims it.
    cfg = DataLoaderConfig(
        tickers=tickers, start=a.start, end=a.end,
        properties=list(DataLoader.PANEL_PROPERTIES), intervals=["1d"],
        index_weights=holdings.to_polars(),
    )
    panel = DataLoader(cfg).load()

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    panel.write_parquet(out)
    print(f"wrote {out}: {panel.shape[0]:,} rows x {panel.shape[1]} columns")


if __name__ == "__main__":
    main()
