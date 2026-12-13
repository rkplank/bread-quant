"""Broad stock universes that aren't hand-picked winners.

sp1500(): current S&P 500 + MidCap 400 + SmallCap 600 members, scraped from Wikipedia
and cached. Still survivorship-biased (only today's members), but far less than a list
of famous winners. Delisted stocks are still missing, so treat results as somewhat optimistic.
"""
from __future__ import annotations

from io import StringIO

import pandas as pd

from .data import CACHE_DIR

PAGES = {
    "sp500": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
    "sp400": "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
    "sp600": "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies",
}


def _symbols_from(url: str) -> list[str]:
    import requests

    html = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (bread-quant research)"}, timeout=30).text
    for table in pd.read_html(StringIO(html)):
        cols = [str(c).lower() for c in table.columns]
        for key in ("symbol", "ticker symbol", "ticker"):
            if key in cols:
                col = table.columns[cols.index(key)]
                return [str(s).strip().replace(".", "-") for s in table[col].dropna()]
    raise ValueError(f"no symbol column found at {url}")


def sp1500(refresh: bool = False) -> list[str]:
    path = CACHE_DIR / "universe_sp1500.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path)["ticker"].tolist()
    CACHE_DIR.mkdir(exist_ok=True)
    tickers = sorted({t for url in PAGES.values() for t in _symbols_from(url)})
    pd.DataFrame({"ticker": tickers}).to_csv(path, index=False)
    print(f"[universe] cached {len(tickers)} S&P 1500 tickers")
    return tickers
