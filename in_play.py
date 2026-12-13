"""Morning scanner: today's stocks in play and their opening-range levels.

Run it after 9:36 AM ET (once the first 5-minute bar is complete):
    python in_play.py --account 15000 --risk 0.01
It scans the S&P 1500, ranks stocks by first-5-minute relative volume (RVOL5), and prints
the opening-range breakout plan for the top names: entry, two stop choices, and size.
Signals are appended to tracker/orb_signals.csv so we can score them later.

Paper trade first. Execution (if you take one): a buy stop-limit just above the 5-min high,
an OTO stop-loss at your chosen stop, and a sell before the close (e.g. 3:50 PM ET).
Yahoo data can lag a little; confirm levels on your Trader+ 5-minute chart before entering.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from bread import indicators as ind
from bread.orb import ORBConfig, first_bar, rvol5
from bread.universe import sp1500

LOG = Path(__file__).resolve().parent / "tracker" / "orb_signals.csv"


def batched(yf, tickers, **kw) -> dict[str, pd.DataFrame]:
    out = {}
    for i in range(0, len(tickers), 100):
        ch = tickers[i:i + 100]
        raw = yf.download(ch, group_by="ticker", progress=False, threads=True, auto_adjust=False, **kw)
        if not isinstance(raw.columns, pd.MultiIndex):
            raw = pd.concat({ch[0]: raw}, axis=1)
        for t in ch:
            try:
                df = raw[t][["Open", "High", "Low", "Close", "Volume"]].dropna()
            except KeyError:
                continue
            if not df.empty:
                out[t] = df
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--account", type=float, default=15_000)
    ap.add_argument("--risk", type=float, default=0.01, help="fraction of account risked per trade")
    ap.add_argument("--cap", type=float, default=0.33, help="max fraction of account per position (no margin)")
    ap.add_argument("--top", type=int, default=10)
    a = ap.parse_args()
    import yfinance as yf

    cfg = ORBConfig()
    tickers = sp1500()
    print(f"Scanning {len(tickers)} stocks...")
    daily = batched(yf, tickers, period="2mo", interval="1d")
    intra = batched(yf, tickers, period="1d", interval="5m", prepost=False)
    today = None
    rows = []
    for t, bars in intra.items():
        if t not in daily or len(daily[t]) < 16:
            continue
        bars = bars.copy()
        bars.index = bars.index.tz_convert("America/New_York")
        today = bars.index[0].date()
        b = first_bar(bars)
        if b is None:
            continue
        d = daily[t]
        d = d[d.index.date < today]                      # history before today only
        atr = ind.atr(d, 14).iloc[-1]
        avg_vol = d["Volume"].iloc[-14:].mean()
        prev_close = d["Close"].iloc[-1]
        rv = rvol5(b["Volume"], avg_vol)
        if b["Open"] < cfg.min_price or avg_vol < cfg.min_avg_volume or atr < cfg.min_atr or not rv >= cfg.min_rvol:
            continue
        side = "LONG" if b["Close"] > b["Open"] else ("SHORT/skip" if b["Close"] < b["Open"] else "doji/skip")
        entry = b["High"]
        stop_bar, stop_atr = b["Low"], b["High"] - cfg.stop_atr_frac * atr
        risk_dollars = a.account * a.risk
        shares_bar = int(min(risk_dollars / max(entry - stop_bar, 0.01), a.account * a.cap / entry))
        rows.append({
            "ticker": t, "side": side, "rvol5": round(rv, 1), "gap": f"{b['Open'] / prev_close - 1:+.1%}",
            "5m_high": round(b["High"], 2), "5m_low": round(b["Low"], 2), "atr": round(atr, 2),
            "entry_above": round(entry + 0.01, 2), "stop_bar": round(stop_bar, 2), "stop_10pctATR": round(stop_atr, 2),
            "shares(bar stop)": shares_bar, "position_$": round(shares_bar * entry),
        })
    if not rows:
        print("No stocks in play found. Run after 9:36 AM ET on a trading day.")
        return
    df = pd.DataFrame(rows).sort_values("rvol5", ascending=False)
    pd.set_option("display.width", 250)
    longs = df[df.side == "LONG"].head(a.top)
    print(f"\nStocks in play {today}, ranked by first-5-minute relative volume (LONG setups):")
    print(longs.to_string(index=False))
    others = df[df.side != "LONG"].head(5)
    if len(others):
        print("\nAlso in play but red first bar (skip in a long-only cash account):")
        print(others[["ticker", "side", "rvol5", "gap"]].to_string(index=False))

    log = longs.assign(date=str(today), scanned_at=datetime.now().strftime("%H:%M"))
    log.to_csv(LOG, mode="a", header=not LOG.exists(), index=False)
    print(f"\nLogged {len(log)} signals to {LOG.name}. Confirm levels on your Trader+ 5-minute chart.")


if __name__ == "__main__":
    main()
