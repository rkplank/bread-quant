"""Daily price data: download from Yahoo Finance (via yfinance) and cache to disk.

Caveat: Yahoo only has tickers that still trade, so delisted losers (e.g. NKLA)
are missing. That survivorship bias makes backtests look better than reality.
Swap in a survivorship-free source (Norgate, Sharadar) later if this goes live.
"""
from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path

import pandas as pd

CACHE_DIR = Path(__file__).resolve().parent.parent / "data_cache"
FIELDS = ["Open", "High", "Low", "Close", "Volume"]


def _cache_path(ticker: str) -> Path:
    return CACHE_DIR / f"{ticker.upper()}.csv"


def _meta_path() -> Path:
    return CACHE_DIR / "_meta.json"


def _load_meta() -> dict:
    try:
        return json.loads(_meta_path().read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def load_prices(
    tickers: list[str],
    start: str = "2012-01-01",
    end: str | None = None,
    refresh: bool = False,
    any_age: bool = False,
    retry_missing: bool = False,
    retries: int = 2,
) -> dict[str, pd.DataFrame]:
    """Return {ticker: DataFrame[Open, High, Low, Close, Volume]} with split/dividend-adjusted prices.

    any_age: use a cached file however old it is (for rerunning a historical report without re-downloading).
    retry_missing: ignore the one-week "Yahoo had nothing" skip list and ask again.
    retries: tickers that come back empty are asked for again this many times, in small batches. Yahoo often
    answers "possibly delisted" for live names under load (AAON, ABR, ACM on Dec 15)."""
    CACHE_DIR.mkdir(exist_ok=True)
    out: dict[str, pd.DataFrame] = {}
    meta = _load_meta()
    # Re-download if not cached, stale (not fetched today), or built for a later start date.
    def stale(t: str) -> bool:
        p = _cache_path(t)
        if any_age and p.exists() and meta.get(t.upper(), "9999") <= start:
            return False
        return (
            not p.exists()
            or date.fromtimestamp(p.stat().st_mtime) < date.today()
            or meta.get(t.upper(), "9999") > start
        )

    # Tickers Yahoo had nothing for (mostly delisted names) aren't retried for a week.
    missing = meta.get("_missing", {})
    def skip(t: str) -> bool:
        seen = missing.get(t.upper())
        return (not refresh and not retry_missing and seen is not None and not _cache_path(t).exists()
                and (date.today() - date.fromisoformat(seen)).days < 7)

    to_fetch = [t for t in tickers if (refresh or stale(t)) and not skip(t)]

    if to_fetch:
        import yfinance as yf

        def fetch(names: list[str], size: int, threads: bool) -> list[str]:
            """Download `names`, cache what comes back, return the ones that came back empty."""
            chunks = [names[i:i + size] for i in range(0, len(names), size)]
            if len(chunks) > 1:
                print(f"[data] downloading {len(names)} tickers in {len(chunks)} batches...")
            empty = []
            for ch in chunks:
                part = yf.download(
                    ch, start=start, end=end, auto_adjust=True,
                    group_by="ticker", progress=False, threads=threads,
                )
                if not isinstance(part.columns, pd.MultiIndex):
                    part = pd.concat({ch[0]: part}, axis=1)
                for t in ch:
                    try:
                        df = part[t][FIELDS].dropna(how="all")
                    except KeyError:
                        df = pd.DataFrame()
                    if df.empty:
                        empty.append(t)
                        continue
                    df.to_csv(_cache_path(t))
                    meta[t.upper()] = start
                    missing.pop(t.upper(), None)
            return empty

        failed = fetch(to_fetch, 100, True)
        for attempt in range(1, retries + 1):
            if not failed:
                break
            print(f"[data] retry {attempt}/{retries}: {len(failed)} tickers came back empty, asking again...")
            time.sleep(3 * attempt)
            failed = fetch(failed, 20, False)
        for t in failed:
            print(f"[data] no data for {t}, skipping")
        for t in to_fetch:
            if not _cache_path(t).exists():
                missing[t.upper()] = date.today().isoformat()
        meta["_missing"] = missing
        _meta_path().write_text(json.dumps(meta, indent=1))

    for t in tickers:
        p = _cache_path(t)
        if not p.exists():
            continue
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        df = df.loc[start:end] if end else df.loc[start:]
        if not df.empty:
            out[t] = df[FIELDS].astype(float)
    return out
