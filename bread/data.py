"""Daily price data: download from Yahoo Finance (via yfinance) and cache to disk.

Caveat: Yahoo only has tickers that still trade, so delisted losers (e.g. NKLA)
are missing. That survivorship bias makes backtests look better than reality.
Swap in a survivorship-free source (Norgate, Sharadar) later if this goes live.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

CACHE_DIR = Path(__file__).resolve().parent.parent / "data_cache"
FIELDS = ["Open", "High", "Low", "Close", "Volume"]


def _cache_path(ticker: str) -> Path:
    return CACHE_DIR / f"{ticker.upper()}.csv"


def load_prices(
    tickers: list[str],
    start: str = "2012-01-01",
    end: str | None = None,
    refresh: bool = False,
) -> dict[str, pd.DataFrame]:
    """Return {ticker: DataFrame[Open, High, Low, Close, Volume]} with split/dividend-adjusted prices."""
    CACHE_DIR.mkdir(exist_ok=True)
    out: dict[str, pd.DataFrame] = {}
    to_fetch = [t for t in tickers if refresh or not _cache_path(t).exists()]

    if to_fetch:
        import yfinance as yf

        raw = yf.download(
            to_fetch, start=start, end=end, auto_adjust=True,
            group_by="ticker", progress=False, threads=True,
        )
        for t in to_fetch:
            try:
                df = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
            except KeyError:
                print(f"[data] no data for {t}, skipping")
                continue
            df = df[FIELDS].dropna(how="all")
            if df.empty:
                print(f"[data] no data for {t}, skipping")
                continue
            df.to_csv(_cache_path(t))

    for t in tickers:
        p = _cache_path(t)
        if not p.exists():
            continue
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        df = df.loc[start:end] if end else df.loc[start:]
        if not df.empty:
            out[t] = df[FIELDS].astype(float)
    return out
