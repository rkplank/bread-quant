"""Daily price data: download from Yahoo Finance (via yfinance) and cache to disk.

Caveat: Yahoo only has tickers that still trade, so delisted losers (e.g. NKLA)
are missing. That survivorship bias makes backtests look better than reality.
Swap in a survivorship-free source (Norgate, Sharadar) later if this goes live.
"""
from __future__ import annotations

import json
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
) -> dict[str, pd.DataFrame]:
    """Return {ticker: DataFrame[Open, High, Low, Close, Volume]} with split/dividend-adjusted prices."""
    CACHE_DIR.mkdir(exist_ok=True)
    out: dict[str, pd.DataFrame] = {}
    meta = _load_meta()
    # Re-download if not cached, stale (not fetched today), or built for a later start date.
    def stale(t: str) -> bool:
        p = _cache_path(t)
        return (
            not p.exists()
            or date.fromtimestamp(p.stat().st_mtime) < date.today()
            or meta.get(t.upper(), "9999") > start
        )

    # Tickers Yahoo had nothing for (mostly delisted names) aren't retried for a week.
    missing = meta.get("_missing", {})
    def skip(t: str) -> bool:
        seen = missing.get(t.upper())
        return (not refresh and seen is not None and not _cache_path(t).exists()
                and (date.today() - date.fromisoformat(seen)).days < 7)

    to_fetch = [t for t in tickers if (refresh or stale(t)) and not skip(t)]

    if to_fetch:
        import yfinance as yf

        chunks = [to_fetch[i:i + 100] for i in range(0, len(to_fetch), 100)]
        if len(chunks) > 1:
            print(f"[data] downloading {len(to_fetch)} tickers in {len(chunks)} batches (first run only)...")
        frames = []
        for ch in chunks:
            part = yf.download(
                ch, start=start, end=end, auto_adjust=True,
                group_by="ticker", progress=False, threads=True,
            )
            if not isinstance(part.columns, pd.MultiIndex):
                part = pd.concat({ch[0]: part}, axis=1)
            frames.append(part)
        raw = pd.concat(frames, axis=1)
        for t in to_fetch:
            try:
                df = raw[t]
            except KeyError:
                print(f"[data] no data for {t}, skipping")
                continue
            df = df[FIELDS].dropna(how="all")
            if df.empty:
                print(f"[data] no data for {t}, skipping")
                continue
            df.to_csv(_cache_path(t))
            meta[t.upper()] = start
            missing.pop(t.upper(), None)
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
