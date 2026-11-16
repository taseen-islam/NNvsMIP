"""
Historical Nasdaq-100 holdings and weights, by quarter.

Source: Invesco QQQ Trust (CIK 1067839) SEC N-PORT filings. QQQ fully
replicates the Nasdaq-100, so its quarter-end holdings are a close proxy for
the index's constituents and weights. Public N-PORT data is quarterly, so
that is the resolution available.

Quarter convention
------------------
The Nasdaq-100 is rebalanced after the close on the third Friday of Mar, Jun,
Sep and Dec, so the portfolio you hold *during* quarter Q is the one set at the
end of quarter Q-1. A snapshot dated 2024-12-31 is therefore labelled
"2025Q1". This also means every quarter's holdings were knowable at the start
of that quarter (no look-ahead). Weights drift with prices inside a quarter;
they are not re-marked daily.

Setup
-----
The SEC blocks requests without a contact in the User-Agent. Put this in the
project's .env (or your shell environment):

    SEC_USER_AGENT="Your Name your.email@example.com"

Usage
-----
    from nasdaq import NasdaqHoldings
    portfolio = NasdaqHoldings().get_holdings("2025-01-01", "2025-12-31")
    portfolio.weights["2025Q1"]      # {"AAPL": 0.087, "NVDA": 0.081, ...}
    portfolio.tickers()              # union of all tickers, for DataLoaderConfig
"""

from __future__ import annotations

import json
import os
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import polars as pl
import requests

QQQ_CIK = "1067839"
MEMBERSHIP_URL = (
    "https://raw.githubusercontent.com/unliftedq/index-constitution/HEAD/history/nasdaq100.csv"
)
NPORT_NS = {"n": "http://www.sec.gov/edgar/nport"}
QUARTER_END_MONTHS = (3, 6, 9, 12)
DEFAULT_CACHE_DIR = Path(__file__).parent / "cache" / "nasdaq"


# ---------------------------------------------------------------------- #
# Quarter helpers
# ---------------------------------------------------------------------- #
def quarter_label(period: pd.Period) -> str:
    """Period('2025Q1') -> '2025Q1'."""
    return f"{period.year}Q{period.quarter}"


def quarters_between(start: str, end: str) -> list[str]:
    """Quarter labels covering [start, end], both ends inclusive.

    quarters_between("2025-02-10", "2025-08-01") -> ["2025Q1", "2025Q2", "2025Q3"]
    """
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    if e < s:
        raise ValueError(f"end ({end}) is before start ({start}).")
    return [quarter_label(p) for p in pd.period_range(s, e, freq="Q")]


def effective_quarter(snapshot_date: str | pd.Timestamp) -> str:
    """Quarter a quarter-end snapshot applies to: the one *after* it."""
    return quarter_label(pd.Period(pd.Timestamp(snapshot_date), freq="Q") + 1)


# ---------------------------------------------------------------------- #
# Result container
# ---------------------------------------------------------------------- #
@dataclass
class NasdaqPortfolio:
    """Holdings by quarter.

    weights:        {"2025Q1": {"AAPL": 0.087, ...}, ...} in quarter order.
                    Weights sum to ~1 within each quarter.
    snapshot_dates: {"2025Q1": "2024-12-31", ...} the filing date each
                    quarter's weights came from.
    """

    weights: dict[str, dict[str, float]]
    snapshot_dates: dict[str, str]

    def tickers(self, quarters: list[str] | None = None) -> list[str]:
        """Sorted union of tickers across quarters (the DataLoader universe)."""
        qs = quarters or list(self.weights)
        return sorted({t for q in qs for t in self.weights[q]})

    def to_list(self) -> list[dict[str, list[tuple[str, float]]]]:
        """[{"2025Q1": [(ticker, weight), ...]}, ...] (list-of-dicts layout)."""
        return [
            {q: sorted(w.items(), key=lambda kv: -kv[1])} for q, w in self.weights.items()
        ]

    def to_polars(self) -> pl.DataFrame:
        """Long format: Quarter, Ticker, Weight, Snapshot_Date."""
        rows = [
            (q, t, w, self.snapshot_dates[q])
            for q, ws in self.weights.items()
            for t, w in ws.items()
        ]
        return pl.DataFrame(
            rows,
            schema=["Quarter", "Ticker", "Weight", "Snapshot_Date"],
            orient="row",
        )


# ---------------------------------------------------------------------- #
# Loader
# ---------------------------------------------------------------------- #
class NasdaqHoldings:
    def __init__(self, user_agent: str | None = None, cache_dir: Path | str | None = None):
        self.user_agent = user_agent or self._find_user_agent()
        self.cache_dir = Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR
        self._session = requests.Session()
        self._last_request = 0.0
        self._membership_df: pd.DataFrame | None = None

    # -- configuration ------------------------------------------------- #
    @staticmethod
    def _find_user_agent() -> str | None:
        ua = os.environ.get("SEC_USER_AGENT")
        if ua:
            return ua
        for env_file in (Path(__file__).parent.parent / ".env", Path.cwd() / ".env"):
            if env_file.is_file():
                for line in env_file.read_text().splitlines():
                    key, _, value = line.partition("=")
                    if key.strip() == "SEC_USER_AGENT" and value.strip():
                        return value.strip().strip("\"'")
        return None

    def _get(self, url: str) -> requests.Response:
        if not self.user_agent:
            raise RuntimeError(
                "SEC requires a contact in the User-Agent. Set SEC_USER_AGENT in "
                '.env, e.g. SEC_USER_AGENT="Your Name your.email@example.com", '
                "or pass user_agent=... to NasdaqHoldings."
            )
        wait = 0.2 - (time.monotonic() - self._last_request)  # SEC limit: 10 req/s
        if wait > 0:
            time.sleep(wait)
        resp = self._session.get(url, headers={"User-Agent": self.user_agent}, timeout=60)
        self._last_request = time.monotonic()
        resp.raise_for_status()
        return resp

    # -- SEC: filings list ---------------------------------------------- #
    def list_filings(self) -> pd.DataFrame:
        """Quarter-end N-PORT filings: one row per report date (latest amendment)."""
        url = f"https://data.sec.gov/submissions/CIK{int(QQQ_CIK):010d}.json"
        j = self._get(url).json()
        frames = [pd.DataFrame(j["filings"]["recent"])]
        for f in j["filings"].get("files", []):  # older filings live on extra pages
            frames.append(
                pd.DataFrame(self._get("https://data.sec.gov/submissions/" + f["name"]).json())
            )
        df = pd.concat(frames, ignore_index=True)
        df = df[df["form"].isin(["NPORT-P", "NPORT-P/A"])].copy()
        df["reportDate"] = pd.to_datetime(df["reportDate"])
        # Keep calendar quarter-end months only (monthly reports also appear).
        df = df[df["reportDate"].dt.month.isin(QUARTER_END_MONTHS)]
        df = df.sort_values("filingDate").drop_duplicates("reportDate", keep="last")
        return df[["accessionNumber", "reportDate", "filingDate"]].sort_values("reportDate")

    # -- SEC: one filing ------------------------------------------------- #
    @staticmethod
    def parse_nport_xml(content: bytes) -> pd.DataFrame:
        """Parse an N-PORT primary_doc.xml into an equity holdings table."""
        root = ET.fromstring(content)
        rows = []
        for s in root.iter(f"{{{NPORT_NS['n']}}}invstOrSec"):

            def txt(tag: str) -> str:
                return (s.findtext(f"n:{tag}", namespaces=NPORT_NS) or "").strip()

            isin = ticker = None
            ids = s.find("n:identifiers", NPORT_NS)
            if ids is not None:
                el = ids.find("n:isin", NPORT_NS)
                isin = el.get("value") if el is not None else None
                el = ids.find("n:ticker", NPORT_NS)
                ticker = el.get("value") if el is not None else None
            rows.append(
                {
                    "name": txt("name"),
                    "cusip": txt("cusip") or None,
                    "isin": isin,
                    "ticker": ticker,
                    "asset_cat": txt("assetCat"),
                    "value_usd": float(txt("valUSD") or 0),
                }
            )
        df = pd.DataFrame(rows, columns=["name", "cusip", "isin", "ticker", "asset_cat", "value_usd"])
        df = df[(df["asset_cat"] == "EC") & (df["value_usd"] > 0)].copy()  # long equities only
        df["weight"] = df["value_usd"] / df["value_usd"].sum()
        return df.drop(columns=["asset_cat"]).reset_index(drop=True)

    def _load_snapshot(self, accession: str) -> pd.DataFrame:
        """Parsed holdings for a filing, cached on disk (filings never change)."""
        path = self.cache_dir / f"{accession}.csv"
        if path.is_file():
            return pd.read_csv(path, dtype={"cusip": str, "isin": str, "ticker": str})
        url = (
            f"https://www.sec.gov/Archives/edgar/data/{QQQ_CIK}/"
            f"{accession.replace('-', '')}/primary_doc.xml"
        )
        df = self.parse_nport_xml(self._get(url).content)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        return df

    # -- ticker resolution ----------------------------------------------- #
    def _resolve_tickers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fill missing tickers (N-PORT often lists only ISIN/CUSIP) via Yahoo search."""
        missing = df["ticker"].isna() | (df["ticker"] == "")
        if not missing.any():
            return df
        import yfinance as yf

        cache_path = self.cache_dir / "id_to_ticker.json"
        cache: dict[str, str | None] = (
            json.loads(cache_path.read_text()) if cache_path.is_file() else {}
        )
        df = df.copy()
        for idx in df.index[missing]:
            ident = df.at[idx, "isin"] or df.at[idx, "cusip"]
            if not ident:
                continue
            if ident not in cache:
                try:
                    quotes = yf.Search(ident, max_results=3).quotes
                    equities = [q for q in quotes if q.get("quoteType") == "EQUITY"]
                    cache[ident] = equities[0]["symbol"] if equities else None
                except Exception:
                    cache[ident] = None
            df.at[idx, "ticker"] = cache[ident]
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, indent=2))
        return df

    # -- point-in-time membership (no weights) ---------------------------- #
    def _membership(self, refresh: bool = False) -> pd.DataFrame:
        """Nasdaq-100 membership spells (symbol, opt_in, opt_out) since 2006.

        Source: github.com/unliftedq/index-constitution (derived from
        Wikipedia). Tickers are canonical current symbols (FB -> META).
        Cached on disk; pass refresh=True to re-download.
        """
        if self._membership_df is None:
            path = self.cache_dir / "nasdaq100_history.csv"
            if refresh or not path.is_file():
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                resp = requests.get(MEMBERSHIP_URL, timeout=30)
                resp.raise_for_status()
                path.write_bytes(resp.content)
            df = pd.read_csv(path, encoding="utf-8-sig", parse_dates=["opt-in", "opt-out"])
            df = df.rename(columns={"opt-in": "opt_in", "opt-out": "opt_out"})
            df["symbol"] = df["symbol"].str.replace(".", "-", regex=False)
            self._membership_df = df
        return self._membership_df

    def members_at(self, date: str | pd.Timestamp) -> list[str]:
        """Tickers in the Nasdaq-100 on `date` (membership only, no weights)."""
        d = pd.Timestamp(date)
        df = self._membership()
        mask = (df["opt_in"] <= d) & (df["opt_out"].isna() | (df["opt_out"] > d))
        return sorted(df.loc[mask, "symbol"].unique())

    def _equal_weight_holdings(self, quarters: list[str]) -> NasdaqPortfolio:
        weights, snaps = {}, {}
        for q in quarters:
            snap_date = (pd.Period(q, freq="Q") - 1).end_time.normalize()
            members = self.members_at(snap_date)
            weights[q] = {t: 1 / len(members) for t in members}
            snaps[q] = snap_date.strftime("%Y-%m-%d")
        return NasdaqPortfolio(weights=weights, snapshot_dates=snaps)

    # -- public API ------------------------------------------------------ #
    def get_holdings(
        self,
        start: str,
        end: str,
        weight_source: str = "nport",
        fill_missing: bool = True,
    ) -> NasdaqPortfolio:
        """Holdings and weights for every quarter overlapping [start, end].

        Args:
            start, end: "YYYY-MM-DD", both inclusive; mapped to quarters.
            weight_source: "nport" (real weights from SEC filings; needs
                SEC_USER_AGENT) or "equal" (membership only, 1/N weights; no
                SEC access needed, for quick tests and universe building).
            fill_missing: If a quarter's snapshot isn't public yet (filings
                appear ~60 days after quarter end), carry forward the most
                recent earlier snapshot, with a warning. Otherwise skip it.
        """
        if weight_source not in ("nport", "equal"):
            raise ValueError("weight_source must be 'nport' or 'equal'.")
        quarters = quarters_between(start, end)
        if weight_source == "equal":
            return self._equal_weight_holdings(quarters)
        filings = self.list_filings()
        filings["quarter"] = filings["reportDate"].map(effective_quarter)
        by_quarter = filings.set_index("quarter")

        weights: dict[str, dict[str, float]] = {}
        snapshot_dates: dict[str, str] = {}
        filled: list[str] = []
        skipped: list[str] = []
        checked: set[str] = set()

        for q in quarters:
            if q in by_quarter.index:
                row = by_quarter.loc[q]
            else:
                earlier = by_quarter.index[by_quarter.index < q]
                if not fill_missing or len(earlier) == 0:
                    skipped.append(q)
                    continue
                row = by_quarter.loc[earlier.max()]
                filled.append(q)
            snap = self._resolve_tickers(self._load_snapshot(row["accessionNumber"]))

            unresolved = snap["ticker"].isna() | (snap["ticker"] == "")
            if unresolved.any():
                print(
                    f"Warning: {q}: {int(unresolved.sum())} holdings without a ticker "
                    f"({snap.loc[unresolved, 'weight'].sum():.2%} of weight) dropped: "
                    f"{list(snap.loc[unresolved, 'name'])}"
                )
            snap = snap[~unresolved]
            # Yahoo uses "-" for share-class dots (BRK.B -> BRK-B).
            snap_tickers = snap["ticker"].str.replace(".", "-", regex=False)
            w = snap.groupby(snap_tickers)["weight"].sum()
            weights[q] = w.sort_values(ascending=False).to_dict()
            snapshot_dates[q] = row["reportDate"].strftime("%Y-%m-%d")

            # Cross-check against independent point-in-time membership.
            if snapshot_dates[q] in checked:
                continue  # carried-forward snapshot already checked
            checked.add(snapshot_dates[q])
            try:
                members = set(self.members_at(row["reportDate"]))
                only_filing = sorted(set(weights[q]) - members)
                only_members = sorted(members - set(weights[q]))
                if only_filing or only_members:
                    print(
                        f"Warning: {q}: filing vs membership list differ at "
                        f"{snapshot_dates[q]}. Only in filing: {only_filing}; "
                        f"only in membership list: {only_members}."
                    )
            except Exception:
                pass  # membership list is a check, not a requirement

        if filled:
            print(
                f"Warning: no snapshot yet for {filled}; carried forward the latest "
                f"available ({snapshot_dates[filled[-1]]})."
            )
        if skipped:
            print(f"Warning: no snapshot available for {skipped}; skipped.")
        return NasdaqPortfolio(weights=weights, snapshot_dates=snapshot_dates)


if __name__ == "__main__":
    p = NasdaqHoldings().get_holdings("2025-01-01", "2026-11-14")
    for q, w in p.weights.items():
        top = list(w.items())[:3]
        print(q, p.snapshot_dates[q], len(w), "holdings; top:", top)
    print(len(p.tickers()), "unique tickers")
