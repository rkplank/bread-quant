"""Backtest the stocks-in-play opening-range breakout on the last ~60 trading days of 5-minute bars.

Free 5-minute data only goes back about 60 days, so this is a SHORT sample (expect a few
hundred to ~1,000 trades). It answers one question: does the edge survive realistic costs?

Usage:
    python orb_test.py                 # S&P 1500, first run downloads 5-min data (~5-10 min)
    python orb_test.py --refresh       # re-download the 5-minute data
"""
from __future__ import annotations

import argparse
import pickle
from dataclasses import replace

import numpy as np
import pandas as pd

from bread import indicators as ind
from bread.data import CACHE_DIR, load_prices
from bread.orb import ORBConfig, first_bar, rvol5, simulate_day
from bread.universe import sp1500

INTRADAY = CACHE_DIR / "intraday_5m_60d.pkl"


def load_intraday(tickers: list[str], refresh: bool) -> dict[str, pd.DataFrame]:
    if INTRADAY.exists() and not refresh:
        return pickle.loads(INTRADAY.read_bytes())
    import yfinance as yf

    out = {}
    chunks = [tickers[i:i + 100] for i in range(0, len(tickers), 100)]
    for n, ch in enumerate(chunks, 1):
        print(f"[intraday] batch {n}/{len(chunks)}")
        raw = yf.download(ch, period="60d", interval="5m", group_by="ticker",
                          auto_adjust=False, prepost=False, progress=False, threads=True)
        if not isinstance(raw.columns, pd.MultiIndex):
            raw = pd.concat({ch[0]: raw}, axis=1)
        for t in ch:
            try:
                df = raw[t][["Open", "High", "Low", "Close", "Volume"]].dropna()
            except KeyError:
                continue
            if not df.empty:
                df.index = df.index.tz_convert("America/New_York")
                out[t] = df
    CACHE_DIR.mkdir(exist_ok=True)
    INTRADAY.write_bytes(pickle.dumps(out))
    return out


def build_candidates(intraday: dict, daily: dict, cfg: ORBConfig) -> pd.DataFrame:
    """One row per stock-day with the info known at 9:35 AM."""
    rows = []
    for t, bars in intraday.items():
        if t not in daily:
            continue
        d = daily[t]
        atr = ind.atr(d, 14).shift(1)                     # known before today's open
        avg_vol = d["Volume"].rolling(14).mean().shift(1)
        for date, day in bars.groupby(bars.index.date):
            b = first_bar(day)
            ts = pd.Timestamp(date)
            if b is None or ts not in d.index:
                continue
            a, v = atr.get(ts, np.nan), avg_vol.get(ts, np.nan)
            if not (np.isfinite(a) and np.isfinite(v)):
                continue
            rv = rvol5(b["Volume"], v)
            if b["Open"] < cfg.min_price or v < cfg.min_avg_volume or a < cfg.min_atr or not rv >= cfg.min_rvol:
                continue
            rows.append({"date": ts, "ticker": t, "open": b["Open"], "atr": a, "avg_vol": v,
                         "rvol": rv, "day": day})
    return pd.DataFrame(rows)


def run(cands: pd.DataFrame, cfg: ORBConfig) -> pd.DataFrame:
    trades = []
    for date, g in cands.groupby("date"):
        for _, r in g.nlargest(cfg.top_n, "rvol").iterrows():
            tr = simulate_day(r["day"], r["atr"], cfg)
            if tr:
                trades.append({"date": date, "ticker": r["ticker"], "rvol": r["rvol"], **tr})
    return pd.DataFrame(trades)


def summary(tr: pd.DataFrame, per_day: int) -> dict:
    if tr.empty:
        return {"trades": 0}
    # Cash-account version: the top `per_day` trades each day, equal weight, no leverage.
    top = tr.sort_values("rvol", ascending=False).groupby("date").head(per_day)
    daily = top.groupby("date").net_ret.mean()
    all_days = tr.date.unique()
    daily = daily.reindex(sorted(all_days), fill_value=0.0)
    return {
        "trades": len(tr), "win_rate": (tr.net_R > 0).mean(),
        "avg_gross_R": tr.gross_R.mean(), "avg_cost_R": tr.cost_R.mean(), "avg_net_R": tr.net_R.mean(),
        f"cash_acct_top{per_day}_total": (1 + daily).prod() - 1,
        "days": len(daily),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--per-day", type=int, default=3, help="trades per day in the cash-account version")
    a = ap.parse_args()

    tickers = sp1500()
    daily = load_prices(tickers, start="2012-01-01")
    intraday = load_intraday(sorted(daily), a.refresh)
    days = sorted({d for df in intraday.values() for d in df.index.date})
    print(f"Intraday data: {len(intraday)} stocks, {len(days)} trading days ({days[0]} to {days[-1]})")

    base = ORBConfig()
    cands = build_candidates(intraday, daily, base)   # RVOL >= 1 and the paper's price/volume/ATR filters
    spy = daily["SPY"]["Close"] if "SPY" in daily else None
    if cands.empty:
        print("No stock-days passed the filters (check that daily data covers the intraday dates; try --refresh).")
        return

    variants = {
        "paper rules: long+short, 10% ATR stop, 5 bps": replace(base, long_only=False),
        "paper rules, zero costs": replace(base, long_only=False, slippage_bps=0),
        "long only, 10% ATR stop, 5 bps": base,
        "long only, stop at 5-min bar, 5 bps": replace(base, stop_mode="bar"),
        "long only, bar stop, RVOL >= 3, 5 bps": replace(base, stop_mode="bar", min_rvol=3.0),
        "long only, bar stop, 10 bps": replace(base, stop_mode="bar", slippage_bps=10),
    }
    rows = {}
    for name, cfg in variants.items():
        c = cands[cands.rvol >= cfg.min_rvol]
        rows[name] = summary(run(c, cfg), a.per_day)
    df = pd.DataFrame(rows).T
    fmt = {c: "{:.1%}".format for c in df.columns if "win" in c or "total" in c}
    fmt |= {c: "{:+.2f}".format for c in df.columns if c.startswith("avg")}
    print(df.to_string(formatters=fmt))
    if spy is not None:
        s = spy.loc[pd.Timestamp(days[0]):pd.Timestamp(days[-1])]
        print(f"\nSPY over the same days: {s.iloc[-1] / s.iloc[0] - 1:+.1%}")
    print("\nR = result in units of the stop distance. cost_R shows how much of each trade's risk the"
          " round-trip slippage eats; with tight stops it's large. 60 days is a small sample: treat this as"
          " a filter, not proof.")


if __name__ == "__main__":
    main()
