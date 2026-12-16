"""Nightly implied-volatility log for the radar's top names.

Why: options prices are the market's own forecast of how much a stock will move. There's no free
IV history, so the only way to test "does IV beat (or add to) the radar?" is to start logging it
now and score it forward after 4-6 weeks.

For each ticker, from Yahoo's option chains:
  near expiry  first expiry at least 4 calendar days out (usually the next weekly)
               atm_iv_near, straddle_near_pct (ATM call + put mid / spot = the implied move to expiry)
  ~30 days     expiry closest to 30 days out: atm_iv_30 (annualized)
ATM = the strike closest to the spot price that both calls and puts list. Mid = (bid + ask) / 2
when both are quoted, else last price (weekend runs often have no live quotes: `quoted` says
which). Yahoo's impliedVolatility is noisy on illiquid strikes; the straddle price is the more
robust number.

Wings (added 2026-12-16, for the short side of the pre-registered pricing test, FINDINGS 2026-12-16): the iron
butterfly's long wings, one strike at least one straddle-mid away from the ATM strike on each side (call wing = lowest
call strike >= K + mid, put wing = highest put strike <= K - mid), with their bid/ask as a % of spot. Rows logged
before this date have no wings, so the short side can only be scored from Dec 16 on.

Rows are appended to tracker/iv_log.csv (re-running the same night replaces that night's rows),
next to the radar's own forecasts for the same names, so the two can be compared later.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

LOG_PATH = Path(__file__).resolve().parent.parent / "tracker" / "iv_log.csv"
# Names reporting within 10 sessions that aren't in the nightly top N (added 2026-12-15): the pre-earnings
# implied move, for testing the earnings-size model against the options market later. Kept out of iv_log.csv
# so the straddle test's population doesn't change.
EARN_LOG_PATH = LOG_PATH.with_name("iv_earn_log.csv")
COLUMNS = ["date", "ticker", "radar_rank", "price", "exp_1d", "exp_5d", "exp_10d", "atr_pct", "reports_10d",
           "expiry_near", "dte_near", "atm_strike", "atm_iv_near", "straddle_near_pct",
           "expiry_30", "dte_30", "atm_iv_30", "quoted",
           "straddle_bid_pct", "straddle_ask_pct", "mean_1d", "mean_5d", "mean_10d", "next_earnings", "when",
           "wing_call_strike", "wing_call_bid_pct", "wing_call_ask_pct",
           "wing_put_strike", "wing_put_bid_pct", "wing_put_ask_pct"]


def _mid(row) -> tuple[float, bool]:
    bid, ask = float(row.get("bid", 0) or 0), float(row.get("ask", 0) or 0)
    if bid > 0 and ask > 0:
        return (bid + ask) / 2, True
    return float(row.get("lastPrice", np.nan) or np.nan), False


def atm(calls: pd.DataFrame, puts: pd.DataFrame, spot: float) -> dict:
    """ATM strike, IV (mean of call and put) and straddle price from one expiry's chain."""
    common = np.intersect1d(calls["strike"].to_numpy(), puts["strike"].to_numpy())
    if not len(common):
        return {}
    k = common[np.argmin(np.abs(common - spot))]
    c = calls.loc[calls["strike"] == k].iloc[0]
    p = puts.loc[puts["strike"] == k].iloc[0]
    cm, cq = _mid(c)
    pm, pq = _mid(p)
    ivs = [float(x) for x in (c.get("impliedVolatility"), p.get("impliedVolatility")) if x is not None and x > 0.01]
    q = cq and pq
    bid = (float(c.get("bid", 0) or 0) + float(p.get("bid", 0) or 0)) / spot if q else np.nan
    ask = (float(c.get("ask", 0) or 0) + float(p.get("ask", 0) or 0)) / spot if q else np.nan
    out = {"strike": float(k), "iv": float(np.mean(ivs)) if ivs else np.nan,
           "straddle_pct": (cm + pm) / spot, "quoted": q, "bid_pct": bid, "ask_pct": ask}
    out.update(wings(calls, puts, float(k), cm + pm, spot))
    return out


def _quote_pct(row, spot: float) -> tuple[float, float]:
    bid, ask = float(row.get("bid", 0) or 0), float(row.get("ask", 0) or 0)
    if ask <= 0:
        return np.nan, np.nan            # no live ask: the wing can't be priced for a buyer
    return bid / spot, ask / spot


def wings(calls: pd.DataFrame, puts: pd.DataFrame, k: float, mid: float, spot: float) -> dict:
    """Iron-butterfly wings one straddle-mid out from the ATM strike k (rounded outward to a listed strike)."""
    out = {}
    if not np.isfinite(mid) or mid <= 0:
        return out
    c = calls.loc[calls["strike"] >= k + mid].sort_values("strike")
    p = puts.loc[puts["strike"] <= k - mid].sort_values("strike")
    if len(c):
        r = c.iloc[0]
        b, a = _quote_pct(r, spot)
        out.update(wing_call_strike=float(r["strike"]), wing_call_bid_pct=b, wing_call_ask_pct=a)
    if len(p):
        r = p.iloc[-1]
        b, a = _quote_pct(r, spot)
        out.update(wing_put_strike=float(r["strike"]), wing_put_bid_pct=b, wing_put_ask_pct=a)
    return out


def pick_expiries(expiries: list[str], asof: pd.Timestamp) -> tuple[str | None, str | None]:
    d = pd.to_datetime(pd.Series(expiries))
    dte = (d - asof.normalize()).dt.days
    near = d[dte >= 4]
    e_near = expiries[near.index[0]] if len(near) else None
    ok = dte[dte >= 4]
    e30 = expiries[(ok - 30).abs().idxmin()] if len(ok) else None
    return e_near, e30


def snapshot(ticker: str, spot: float, asof: pd.Timestamp) -> dict:
    import yfinance as yf

    t = yf.Ticker(ticker)
    exps = list(t.options or [])
    if not exps:
        return {}
    e_near, e30 = pick_expiries(exps, asof)
    out = {}
    for tag, e in (("near", e_near), ("30", e30)):
        if e is None:
            continue
        ch = t.option_chain(e)
        a = atm(ch.calls, ch.puts, spot)
        if not a:
            continue
        out[f"expiry_{tag}"] = e
        out[f"dte_{tag}"] = (pd.Timestamp(e) - asof.normalize()).days
        if tag == "near":
            out.update(atm_strike=a["strike"], atm_iv_near=a["iv"], straddle_near_pct=a["straddle_pct"], quoted=a["quoted"],
                       straddle_bid_pct=a["bid_pct"], straddle_ask_pct=a["ask_pct"],
                       **{c: a[c] for c in a if c.startswith("wing_")})
        else:
            out["atm_iv_30"] = a["iv"]
    return out


def log_iv(radar: pd.DataFrame, asof: pd.Timestamp, path: Path = LOG_PATH, verbose: bool = True) -> pd.DataFrame:
    """radar: index = ticker, columns price, exp_1d, exp_5d, exp_10d, atr_pct, reports_10d (in rank order)."""
    rows = []
    for rank, (tk, r) in enumerate(radar.iterrows(), start=1):
        try:
            snap = snapshot(tk, float(r["price"]), asof)
        except Exception as e:
            if verbose:
                print(f"[iv] {tk}: {e}")
            snap = {}
        rows.append({"date": str(asof.date()), "ticker": tk, "radar_rank": rank, **r.to_dict(), **snap})
    new = pd.DataFrame(rows).reindex(columns=COLUMNS)
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        old = pd.read_csv(path, dtype={"date": str})
        old = old[old["date"] != str(asof.date())]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False, float_format="%.5g")
    if verbose:
        got = new[new["date"] == str(asof.date())]
        print(f"[iv] logged {got['atm_iv_near'].notna().sum()} / {len(got)} names with option data to {path.name}"
              f" ({int(got['quoted'].fillna(False).astype(bool).sum())} with live bid/ask)")
    return new
