"""GICS sector and sub-industry for today's S&P 1500, scraped from the same Wikipedia lists as
bread.universe.sp1500() and cached in data_cache/gics_sp1500.csv.

Used to find industry peers (e.g. "a peer reports earnings tonight"). This is today's classification
only: past S&P 500 members that are no longer listed get no group, so they never count as peers.
"""
from __future__ import annotations

from io import StringIO

import pandas as pd

from .data import CACHE_DIR
from .universe import PAGES


def parse_gics_table(tables: list[pd.DataFrame]) -> pd.DataFrame:
    """First table with a symbol column and GICS columns -> ticker, sector, sub_industry."""
    for t in tables:
        cols = {str(c).strip().lower(): c for c in t.columns}
        sym = next((cols[k] for k in ("symbol", "ticker symbol", "ticker") if k in cols), None)
        sub = next((c for k, c in cols.items() if "sub-industry" in k or "sub industry" in k), None)
        sec = next((c for k, c in cols.items() if "sector" in k), None)
        if sym is None or (sub is None and sec is None):
            continue
        sector = t[sec].astype(str).str.strip() if sec is not None else pd.Series("", index=t.index)
        out = pd.DataFrame({
            "ticker": t[sym].astype(str).str.strip().str.replace(".", "-", regex=False),
            "sector": sector,
            "sub_industry": t[sub].astype(str).str.strip() if sub is not None else sector,
        })
        return out[out["ticker"].ne("") & out["ticker"].ne("nan")].reset_index(drop=True)
    raise ValueError("no table with a symbol column and GICS sector / sub-industry columns")


def gics(refresh: bool = False) -> pd.DataFrame:
    """index ticker -> columns sector, sub_industry (today's S&P 500 + 400 + 600)."""
    path = CACHE_DIR / "gics_sp1500.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path).set_index("ticker")
    import requests

    frames = []
    for url in PAGES.values():
        html = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (bread-quant research)"}, timeout=30).text
        frames.append(parse_gics_table(pd.read_html(StringIO(html))))
    df = pd.concat(frames, ignore_index=True).drop_duplicates("ticker").set_index("ticker")
    CACHE_DIR.mkdir(exist_ok=True)
    df.to_csv(path)
    print(f"[sectors] cached GICS sector / sub-industry for {len(df)} tickers")
    return df
