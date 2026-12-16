"""Tiingo end-of-day prices (free tier) for names Yahoo no longer carries, mostly delisted companies.

Free tier, as of Dec 2026: 50 requests/hour, 1,000/day, 500 unique symbols/month. Every symbol asked for counts
toward the 500, found or not, so this module paces itself (one request per 75 s), keeps a local log of the
symbols used this month, and refuses to go over a budget you set. API key: env var TIINGO_API_KEY (never commit it).

Cache: data_cache/tiingo/
  supported_tickers.csv   Tiingo's symbol list (ticker, exchange, assetType, priceCurrency, startDate, endDate)
  px/<SYMBOL>.csv         full daily history as Tiingo returned it (raw and adjusted OHLCV)
  _usage.json             {"YYYY-MM": [symbols asked for], "last_request": epoch seconds, "day", "day_requests"}
"""
from __future__ import annotations

import io
import json
import os
import time
import zipfile
from datetime import date

import pandas as pd

from bread.data import CACHE_DIR

DIR = CACHE_DIR / "tiingo"
TICKERS_URL = "https://apimedia.tiingo.com/docs/tiingo/daily/supported_tickers.zip"
PRICES_URL = "https://api.tiingo.com/tiingo/daily/{sym}/prices"
MONTHLY_SYMBOLS = 500
DAILY_REQUESTS = 1000
SECONDS_PER_REQUEST = 75          # 48/hour, under the 50/hour cap


class QuotaExceeded(RuntimeError):
    pass


def norm(sym) -> str:
    return str(sym or "").upper().strip().replace(".", "-").replace("/", "-")


def _key() -> str:
    k = os.environ.get("TIINGO_API_KEY", "").strip()
    if not k:
        raise SystemExit('Set your Tiingo key first:  $env:TIINGO_API_KEY = "paste-key-here"')
    return k


def _usage() -> dict:
    try:
        return json.loads((DIR / "_usage.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _save_usage(u: dict) -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    (DIR / "_usage.json").write_text(json.dumps(u, indent=1))


def used_this_month(today: date | None = None) -> list[str]:
    return _usage().get((today or date.today()).strftime("%Y-%m"), [])


def supported_tickers(refresh: bool = False) -> pd.DataFrame:
    path = DIR / "supported_tickers.csv"
    if not path.exists() or refresh:
        import requests

        r = requests.get(TICKERS_URL, timeout=120)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            df = pd.read_csv(z.open(z.namelist()[0]))
        DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    df = pd.read_csv(path)
    for c in ("startDate", "endDate"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    df["ticker"] = df["ticker"].map(norm)
    return df


def match_symbol(st: pd.DataFrame, symbol, when: pd.Timestamp, slack_days: int = 7) -> tuple[str | None, str]:
    """The Tiingo row for `symbol` that was trading on `when` (US stock, USD). Returns (symbol, why).
    'ambiguous' if two listings of that symbol cover the date (a reused ticker we can't tell apart)."""
    s = norm(symbol)
    if not s:
        return None, "no_symbol"
    rows = st[(st["ticker"] == s)]
    if rows.empty:
        return None, "not_listed"
    rows = rows[(rows.get("assetType", "Stock").fillna("Stock") == "Stock")
                & (rows.get("priceCurrency", "USD").fillna("USD") == "USD")]
    slack = pd.Timedelta(days=slack_days)
    cover = rows[(rows["startDate"] <= when + slack) & ((rows["endDate"] >= when - slack) | rows["endDate"].isna())]
    if cover.empty:
        return None, "dates_dont_cover"
    if len(cover) > 1:
        return None, "ambiguous"
    return s, "ok"


def cached_prices(sym: str) -> pd.DataFrame | None:
    path = DIR / "px" / f"{norm(sym)}.csv"
    if not path.exists():
        return None
    if path.stat().st_size < 10:
        return pd.DataFrame()
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df                             # empty frame = Tiingo had nothing (still counted as asked)


def fetch_prices(sym: str, budget: int, start: str = "2005-06-01") -> pd.DataFrame | None:
    """One request for the full daily history. Cached forever (history doesn't change). Raises QuotaExceeded
    if this would be symbol number budget+1 this month, or Tiingo says the limit is hit."""
    import requests

    sym = norm(sym)
    hit = cached_prices(sym)
    if hit is not None:
        return hit
    u = _usage()
    month = date.today().strftime("%Y-%m")
    used = u.setdefault(month, [])
    if sym not in used and len(used) >= budget:
        raise QuotaExceeded(f"{len(used)} symbols used this month (budget {budget})")
    day = date.today().isoformat()
    if u.get("day") != day:
        u["day"], u["day_requests"] = day, 0
    if u["day_requests"] >= DAILY_REQUESTS - 10:
        raise QuotaExceeded(f"{u['day_requests']} requests today (daily cap {DAILY_REQUESTS})")
    wait = u.get("last_request", 0) + SECONDS_PER_REQUEST - time.time()
    if wait > 0:
        time.sleep(wait)
    r = requests.get(PRICES_URL.format(sym=sym), params={"startDate": start, "token": _key()}, timeout=60)
    u["last_request"] = time.time()
    u["day_requests"] = u.get("day_requests", 0) + 1
    if sym not in used:
        used.append(sym)
    _save_usage(u)
    if r.status_code == 429 or (r.status_code != 200 and "limit" in r.text[:300].lower()):
        raise QuotaExceeded(f"Tiingo refused: {r.status_code} {r.text[:200]}")
    path = DIR / "px" / f"{sym}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    if r.status_code == 404:
        path.write_text("")
        return pd.DataFrame()
    r.raise_for_status()
    df = pd.DataFrame(r.json())
    if df.empty:
        path.write_text("")
        return df
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    df = df.set_index("date").sort_index()
    df.to_csv(path)
    return df


def as_ohlcv(df: pd.DataFrame | None) -> pd.DataFrame | None:
    """Tiingo columns -> the repo's Open/High/Low/Close/Volume (split- and dividend-adjusted), plus RawClose."""
    if df is None or df.empty or "adjClose" not in df:
        return None
    out = pd.DataFrame({"Open": df["adjOpen"], "High": df["adjHigh"], "Low": df["adjLow"], "Close": df["adjClose"],
                        "Volume": df["adjVolume"], "RawClose": df["close"], "RawVolume": df["volume"]}).astype(float)
    return out[out["Close"] > 0]


def candidates(form4_symbol, company_symbols=()) -> list[str]:
    """Symbols to look for, in order: the Form 4 symbol at the signal, the same with a Q (bankruptcy) suffix, then
    every other symbol the company used on its Form 4s (latest first), each also with Q. Tiingo files a dead
    company's whole history under its FINAL ticker (SHLDQ, not SHLD)."""
    out = []
    for s in [form4_symbol, *company_symbols]:
        s = norm(s)
        if not s:
            continue
        q = s[:-1] if s.endswith("Q") and len(s) > 1 else s + "Q"     # add the bankruptcy Q, or drop it
        for c in (s, q):
            if c and c not in out:
                out.append(c)
    return out


def covering(st: pd.DataFrame, form4_symbol, company_symbols, when: pd.Timestamp) -> tuple[list[str], str]:
    """Candidate symbols with exactly one Tiingo listing covering `when`, in candidate order. Second value: the
    first candidate's failure reason when none cover (no_symbol / not_listed / dates_dont_cover / ambiguous)."""
    cands = candidates(form4_symbol, company_symbols)
    if not cands:
        return [], "no_symbol"
    ok, first_why = [], None
    for c in cands:
        sym, why = match_symbol(st, c, when)
        if sym:
            ok.append(sym)
        else:
            first_why = first_why or why
    return ok, first_why or "ok"
