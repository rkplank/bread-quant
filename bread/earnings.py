"""Earnings dates: history from SEC EDGAR, upcoming dates from Yahoo.

Why: scheduled earnings are the biggest known cause of big next-day moves, so the volatility
radar should know when a stock reports. Free data, no API key.

History: every US company files an 8-K with Item 2.02 ("Results of Operations") when it
releases earnings. EDGAR's submissions API lists each filing with its acceptance timestamp (UTC),
so we can tell after-close reports (move happens next session) from pre-open reports (move
happens the same session). Coverage is roughly 2004+ for the companies in our universe.

SEC asks automated clients to identify themselves. Set an environment variable once:
    $env:SEC_USER_AGENT = "bread-quant your-email@example.com"      # PowerShell, this session
    setx SEC_USER_AGENT "bread-quant your-email@example.com"        # PowerShell, permanently
The value is only sent to sec.gov. Results are cached in data_cache/earnings/.

Main entry point:
    earnings_panel(tickers, dates) -> DataFrame[date x ticker] of bool
        True on date d when the company reports between d's close and the next session's open
        (after the close on d, or before the open on the next session). Use it as a feature for
        "big move tomorrow".

Caveats:
- A few companies file the 8-K a day or more after the press release; those events land late.
- Unscheduled preliminary results (also Item 2.02) are included; they're real events, but a
  trader wouldn't have known about them the evening before. They're a small share.
- Companies that changed tickers or were acquired may be missing (no CIK for the ticker).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pandas as pd

from .data import CACHE_DIR

EARN_DIR = CACHE_DIR / "earnings"
TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SUBMISSIONS_FILE_URL = "https://data.sec.gov/submissions/{name}"
OPEN_ET = pd.Timedelta(hours=9, minutes=30)


# ---------------------------------------------------------------- SEC download + cache

def _user_agent() -> str:
    ua = os.environ.get("SEC_USER_AGENT", "").strip()
    if not ua:
        raise RuntimeError(
            "Set SEC_USER_AGENT first, e.g. in PowerShell:\n"
            '  $env:SEC_USER_AGENT = "bread-quant your-email@example.com"\n'
            "SEC requires a contact in the User-Agent for automated downloads."
        )
    return ua


def _get_json(url: str) -> dict:
    import requests

    for attempt in range(4):
        r = requests.get(url, headers={"User-Agent": _user_agent(), "Accept-Encoding": "gzip"}, timeout=30)
        if r.status_code == 200:
            time.sleep(0.12)  # SEC limit is 10 requests/second
            return r.json()
        if r.status_code == 404:
            return {}
        time.sleep(2 ** attempt)
    r.raise_for_status()
    return {}


def ticker_to_cik(refresh: bool = False) -> dict[str, int]:
    path = EARN_DIR / "_ciks.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    EARN_DIR.mkdir(parents=True, exist_ok=True)
    raw = _get_json(TICKER_MAP_URL)
    m = {v["ticker"].upper().replace(".", "-"): int(v["cik_str"]) for v in raw.values()}
    path.write_text(json.dumps(m))
    return m


def parse_filings(block: dict) -> pd.DataFrame:
    """Turn one EDGAR 'filings' block (columnar lists) into rows of Item 2.02 8-Ks."""
    if not block or "form" not in block:
        return pd.DataFrame(columns=["filed", "accepted"])
    df = pd.DataFrame({
        "form": block.get("form", []),
        "items": block.get("items", [""] * len(block.get("form", []))),
        "filed": block.get("filingDate", []),
        "accepted": block.get("acceptanceDateTime", []),
    })
    is_8k = df["form"] == "8-K"  # skip 8-K/A amendments (re-filings of old news)
    has_202 = df["items"].fillna("").str.split(",").apply(lambda xs: "2.02" in [x.strip() for x in xs])
    return df[is_8k & has_202][["filed", "accepted"]].copy()


def _accepted_et(s: pd.Series) -> pd.Series:
    """Raw EDGAR acceptanceDateTime ('...Z') -> naive UTC timestamps (what the cache stores)."""
    return pd.to_datetime(s.str.replace("Z", "", regex=False).str.slice(0, 19), errors="coerce")


def to_eastern(ts) -> pd.Series:
    """Cached UTC timestamps -> naive US/Eastern wall time (handles daylight saving).
    Checked on the user's data (Dec 2026): 46% of filings stamped 20-22h UTC = 16-18h ET after-close."""
    t = pd.to_datetime(pd.Series(ts), errors="coerce")
    return t.dt.tz_localize("UTC").dt.tz_convert("America/New_York").dt.tz_localize(None)


def edgar_earnings(ticker: str, refresh: bool = False) -> pd.DataFrame:
    """All Item 2.02 8-K filings for a ticker: columns filed (date), accepted (UTC timestamp)."""
    EARN_DIR.mkdir(parents=True, exist_ok=True)
    path = EARN_DIR / f"{ticker.upper()}.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, parse_dates=["filed", "accepted"])
    cik = ticker_to_cik().get(ticker.upper())
    if cik is None:
        out = pd.DataFrame(columns=["filed", "accepted"])
    else:
        sub = _get_json(SUBMISSIONS_URL.format(cik=cik))
        filings = sub.get("filings", {})
        parts = [parse_filings(filings.get("recent", {}))]
        for f in filings.get("files", []):  # older history lives in extra pages
            parts.append(parse_filings(_get_json(SUBMISSIONS_FILE_URL.format(name=f["name"]))))
        out = pd.concat(parts, ignore_index=True)
        out["filed"] = pd.to_datetime(out["filed"])
        out["accepted"] = _accepted_et(out["accepted"].astype(str))
        out = out.dropna().drop_duplicates().sort_values("accepted").reset_index(drop=True)
    out.to_csv(path, index=False)
    return out


# ---------------------------------------------------------------- events -> panel

def reaction_day(accepted: pd.Timestamp, sessions: pd.DatetimeIndex) -> pd.Timestamp | None:
    """First trading session whose open comes after the announcement."""
    day = accepted.normalize()
    if accepted - day < OPEN_ET:
        i = sessions.searchsorted(day, side="left")      # pre-open: this session (or next if holiday)
    else:
        i = sessions.searchsorted(day, side="right")     # during/after the session: next session
    return sessions[i] if i < len(sessions) else None


def events_to_panel(events: dict[str, list[pd.Timestamp]], dates: pd.DatetimeIndex) -> pd.DataFrame:
    """events: {ticker: [announcement timestamps, ET]}. Returns bool[date x ticker]:
    True on date d when the reaction session is the session right after d."""
    dates = pd.DatetimeIndex(dates).normalize()
    out = pd.DataFrame(False, index=dates, columns=list(events))
    for t, stamps in events.items():
        for ts in stamps:
            r = reaction_day(pd.Timestamp(ts), dates)
            if r is None:
                continue
            j = dates.get_loc(r)
            if j > 0:
                out.iat[j - 1, out.columns.get_loc(t)] = True
    return out


def earnings_panel(tickers: list[str], dates, refresh: bool = False, verbose: bool = True) -> pd.DataFrame:
    """bool[date x ticker]: earnings between this date's close and the next session's open.

    `dates` should be the trading calendar (e.g. the price panel's index). The last date can
    only be True if the filing is already in EDGAR, so for tonight's list use upcoming_earnings().
    """
    dates = pd.DatetimeIndex(dates)
    events, missing = {}, []
    todo = [t for t in tickers if refresh or not (EARN_DIR / f"{t.upper()}.csv").exists()]
    if todo and verbose:
        print(f"[earnings] downloading EDGAR filings for {len(todo)} tickers (~{len(todo) // 5 + 1}s, first run only)...")
    for t in tickers:
        try:
            df = edgar_earnings(t, refresh=refresh)
        except RuntimeError:  # missing SEC_USER_AGENT: stop and say so
            raise
        except Exception as e:  # network hiccup on one name shouldn't kill the run
            if verbose:
                print(f"[earnings] {t}: {e}")
            df = pd.DataFrame(columns=["accepted"])
        if df.empty:
            missing.append(t)
        events[t] = list(to_eastern(df["accepted"]).dropna())
    if missing and verbose:
        print(f"[earnings] no EDGAR earnings found for {len(missing)} tickers (e.g. {', '.join(missing[:8])})")
    return events_to_panel(events, dates)


def upcoming_earnings(tickers: list[str], after: pd.Timestamp) -> pd.DataFrame:
    """Next earnings date and timing from Yahoo, for tonight's list. Columns: next_earnings, when.
    `when` is BMO (before open), AMC (after close) or '' if Yahoo gives no time."""
    import yfinance as yf

    rows = {}
    for t in tickers:
        try:
            ed = yf.Ticker(t).get_earnings_dates(limit=8)
            if ed is None or ed.empty:
                rows[t] = ("", "")
                continue
            idx = ed.index.tz_convert("America/New_York").tz_localize(None)
            fut = idx[idx.normalize() >= pd.Timestamp(after).normalize()]
            if not len(fut):
                rows[t] = ("", "")
                continue
            nxt = fut.min()
            tod = nxt - nxt.normalize()
            when = "" if tod == pd.Timedelta(0) else ("BMO" if tod < OPEN_ET else ("AMC" if nxt.hour >= 16 else ""))
            rows[t] = (str(nxt.date()), when)
        except Exception:
            rows[t] = ("?", "")
    return pd.DataFrame(rows, index=["next_earnings", "when"]).T


def reports_tonight(upcoming: pd.DataFrame, today: pd.Timestamp, next_session: pd.Timestamp) -> pd.Series:
    """From upcoming_earnings(): True if the report lands between today's close and the next open."""
    d = pd.to_datetime(upcoming["next_earnings"], errors="coerce")
    amc_today = (d == today.normalize()) & (upcoming["when"] != "BMO")
    bmo_next = (d == next_session.normalize()) & (upcoming["when"] != "AMC")
    return amc_today | bmo_next


def reports_within(upcoming: pd.DataFrame, today: pd.Timestamp, sessions) -> pd.Series:
    """From upcoming_earnings(): True if the market reacts to the report in one of `sessions`
    (the next h trading days after today). With sessions = [next session] this is reports_tonight()."""
    sessions = pd.DatetimeIndex(sessions).normalize()
    d = pd.to_datetime(upcoming["next_earnings"], errors="coerce")
    when = upcoming["when"]
    today = pd.Timestamp(today).normalize()
    first, lastd = sessions[0], sessions[-1]
    amc_today = (d == today) & (when != "BMO")
    inside = (d >= first) & (d <= lastd)
    after_last = (d == lastd) & (when == "AMC")          # reacts the session after the window
    return amc_today | (inside & ~after_last)
