"""Live levels for scout ideas: trend status, stop, and position size.

Usage:
    python scout_check.py CIEN IESC LKQ MTDR MLYS --account 15000
    python scout_check.py SENS --account 15000 --cap 0.30 --stop-atr 2

For each ticker it prints the last close, trend status (above 50/200-day SMA),
distance from the 52-week high, liquidity, a 2-ATR stop, and the share count at
your position cap with the dollar loss if the stop is hit.
"""
from __future__ import annotations

import argparse

import pandas as pd

from bread import indicators as ind
from bread.data import load_prices


def check(df: pd.DataFrame, account: float, cap: float, stop_atr: float) -> dict:
    c = df["Close"]
    last = c.iloc[-1]
    sma50, sma200 = ind.sma(c, 50).iloc[-1], ind.sma(c, 200).iloc[-1]
    a = ind.atr(df, 14).iloc[-1]
    hi52, lo52 = c.iloc[-252:].max(), c.iloc[-252:].min()
    dvol = (c * df["Volume"]).iloc[-20:].mean()
    stop = last - stop_atr * a
    shares = int(account * cap / last)
    return {
        "close": round(last, 2),
        "trend": "UP" if last > sma50 > sma200 else ("above50" if last > sma50 else "DOWN"),
        "vs_50d": f"{last / sma50 - 1:+.1%}",
        "vs_200d": f"{last / sma200 - 1:+.1%}" if pd.notna(sma200) else "n/a",
        "off_52w_high": f"{last / hi52 - 1:.0%}",
        "atr_pct": f"{a / last:.1%}",
        "dollar_vol_20d": f"${dvol / 1e6:,.0f}M",
        "stop": round(stop, 2),
        "shares_at_cap": shares,
        "loss_at_stop": f"${shares * (last - stop):,.0f} ({shares * (last - stop) / account:.1%})",
        "breakout_lvl_20d": round(c.iloc[-21:-1].max(), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tickers", nargs="+")
    ap.add_argument("--account", type=float, default=15_000)
    ap.add_argument("--cap", type=float, default=0.30, help="max fraction of account per position")
    ap.add_argument("--stop-atr", type=float, default=2.0)
    a = ap.parse_args()
    tickers = [t.upper() for t in a.tickers]
    prices = load_prices(sorted(set(tickers) | {"SPY"}), start="2024-01-01")

    spy = prices["SPY"]["Close"]
    spy_ok = spy.iloc[-1] > ind.sma(spy, 200).iloc[-1]
    print(f"Market filter: SPY {'ABOVE' if spy_ok else 'BELOW'} its 200-day SMA "
          f"({spy.iloc[-1] / ind.sma(spy, 200).iloc[-1] - 1:+.1%}) as of {spy.index[-1].date()}\n")

    rows = {t: check(prices[t], a.account, a.cap, a.stop_atr) for t in tickers if t in prices}
    pd.set_option("display.width", 220)
    print(pd.DataFrame(rows).T.to_string())
    print("\ntrend UP = close > 50d > 200d (the model's entry condition). "
          "breakout_lvl_20d = prior 20-day high close; a close above it is the entry trigger.")


if __name__ == "__main__":
    main()
