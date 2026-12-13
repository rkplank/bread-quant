"""Broad stock universes that aren't hand-picked winners.

sp1500(): current S&P 500 + MidCap 400 + SmallCap 600 members, scraped from Wikipedia
and cached. Still survivorship-biased (only today's members), but far less than a list
of famous winners. Delisted stocks are still missing, so treat results as somewhat optimistic.

sp500_membership(): point-in-time S&P 500 membership since 1996 (survivorship fix for tests).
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


# ---------------------------------------------------------------- point-in-time S&P 500
#
# Survivorship fix. fja05680/sp500 on GitHub keeps every S&P 500 membership list since 1996
# (one row per change date). Using it, a stock only counts on days it was actually in the index,
# so names that crashed out are included while they were members and today's winners aren't
# included before they got in. S&P 400/600 have no comparable free history.
#
# Limits: Yahoo has no prices for most delisted companies (acquired or bankrupt), so those
# member-days are lost; the test prints how many. Renamed tickers are mapped to their current
# Yahoo symbol below (Yahoo keeps the history under the new name).

PIT_URL = ("https://raw.githubusercontent.com/fja05680/sp500/master/"
           "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv")

# old symbol -> current Yahoo symbol, same company (history continues under the new ticker)
ALIASES = {
    "FB": "META", "ANTM": "ELV", "ABC": "COR", "PKI": "RVTY", "FLT": "CPAY", "WLTW": "WTW",
    "RE": "EG", "HFC": "DINO", "BLL": "BALL", "HCP": "DOC", "PEAK": "DOC", "FBHS": "FBIN",
    "GPS": "GAP", "COG": "CTRA", "SYMC": "GEN", "NLOK": "GEN", "JEC": "J", "LB": "BBWI",
    "KORS": "CPRI", "DWDP": "DD", "UTX": "RTX", "BBT": "TFC", "SQ": "XYZ",
}


def yahoo_symbol(t: str) -> str:
    t = str(t).strip()
    return ALIASES.get(t, t.replace(".", "-"))


def sp500_history(refresh: bool = False, max_age_days: int = 30) -> pd.DataFrame:
    """Rows: change date -> list of member symbols (Yahoo style). Cached in data_cache/."""
    import time

    path = CACHE_DIR / "sp500_history.csv"
    fresh = path.exists() and (time.time() - path.stat().st_mtime) < max_age_days * 86400
    if not fresh or refresh:
        import requests

        CACHE_DIR.mkdir(exist_ok=True)
        try:
            r = requests.get(PIT_URL, timeout=60)
            r.raise_for_status()
            path.write_text(r.text, encoding="utf-8")
            print("[universe] downloaded point-in-time S&P 500 membership (fja05680/sp500)")
        except Exception as e:
            if not path.exists():
                raise
            print(f"[universe] couldn't refresh S&P 500 history ({e}); using cached copy")
    df = pd.read_csv(path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    df["tickers"] = df["tickers"].str.split(",").map(lambda xs: sorted({yahoo_symbol(x) for x in xs if x}))
    return df


def sp500_ever(since: str = "2011-01-01", hist: pd.DataFrame | None = None) -> list[str]:
    """Every symbol that was an S&P 500 member at any point since `since`."""
    hist = sp500_history() if hist is None else hist
    i = max(int(hist["date"].searchsorted(pd.Timestamp(since), side="right")) - 1, 0)
    return sorted(set().union(*hist["tickers"].iloc[i:]))


def sp500_membership(dates, tickers: list[str] | None = None, hist: pd.DataFrame | None = None) -> pd.DataFrame:
    """bool[date x ticker]: was the stock in the S&P 500 on that date (as known that day).
    Dates after the file's last row keep the last known list."""
    hist = sp500_history() if hist is None else hist
    dates = pd.DatetimeIndex(dates)
    row = hist["date"].searchsorted(dates, side="right") - 1        # last change on or before each date
    cols = sorted(set(tickers) if tickers is not None else set().union(*hist["tickers"]))
    pos = {t: j for j, t in enumerate(cols)}
    import numpy as np

    by_row = {}
    for r in np.unique(row[row >= 0]):
        v = np.zeros(len(cols), dtype=bool)
        idx = [pos[t] for t in hist["tickers"].iat[r] if t in pos]
        v[idx] = True
        by_row[r] = v
    blank = np.zeros(len(cols), dtype=bool)
    mat = np.vstack([by_row.get(r, blank) for r in row]) if len(row) else np.zeros((0, len(cols)), bool)
    return pd.DataFrame(mat, index=dates, columns=cols)
