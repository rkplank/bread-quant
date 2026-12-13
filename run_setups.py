"""Compare classic RSI / moving-average / volume setups, on two universes.

  etfs   : broad index and sector ETFs. No hindsight stock picking, the fairest test.
  stocks : the v1 growth list. Optimistic (survivorship bias); shown with the
           top-5 winners removed as a reality check.

Usage:
    python run_setups.py                         # all presets, both universes (~3-5 min)
    python run_setups.py --setup rsi_pullback --rsi-len 14 --rsi-entry 30 --rsi-exit 70
    python run_setups.py --setup ma_cross --fast 9 --slow 20 --vol-mult 2
    python run_setups.py --setup rsi_volume --rsi-len 14 --rsi-entry 30 --universe stocks
    python run_setups.py --universe sp1500 --only episodic   # catalyst gap-ups on ~1,500 stocks

Signals are computed at the close and executed at the next open, which is exactly the
"plan Sunday / trade in the morning" routine.
"""
from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np
import pandas as pd

from bread.backtest import Config, metrics, run_backtest
from bread.data import load_prices
from bread.universe import sp1500
from run_backtest import DEFAULT_UNIVERSE

ETFS = ["QQQ", "IWM", "DIA", "XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB",
        "SMH", "XBI", "KRE", "XHB", "GDX", "TLT", "GLD", "EFA"]
SPLIT = pd.Timestamp("2020-01-01")

# Mean-reversion setups have their own exits, so no trailing stop or time stop; a wide
# 3-ATR disaster stop and a 10-day max hold. Trend setups keep the trailing stop.
MR = dict(stop_atr=3.0, trail_atr=0.0, time_stop_days=10_000, max_hold=10)
TREND = dict(stop_atr=2.0, trail_atr=3.0, time_stop_days=10_000)
PRESETS = {
    "breakout (v1, no time stop)": dict(setup="breakout", **TREND),
    "rsi2 pullback <10, exit >70 or >5d SMA": dict(setup="rsi_pullback", rsi_len=2, rsi_entry=10, rsi_exit=70, **MR),
    "rsi14 pullback <30, exit >70": dict(setup="rsi_pullback", rsi_len=14, rsi_entry=30, rsi_exit=70, exit_sma=0, **MR),
    "rsi14 cross up 30 + 1.5x volume": dict(setup="rsi_volume", rsi_len=14, rsi_entry=30, rsi_exit=70, **MR),
    "9/20 SMA cross + 1.5x volume": dict(setup="ma_cross", fast_sma=9, slow_sma=20, vol_mult=1.5, **TREND),
    # Episodic pivot: gap >= 8% on >= 2x volume, closes in the top half of its range.
    # Buy stop above the gap day's high the next day, stop under the gap day's low,
    # sell a third after 4 days (stop to breakeven), exit the rest on a close below the 10/20-day SMA.
    "episodic pivot, trail 10d SMA": dict(setup="episodic_pivot", entry_mode="stop_high", stop_mode="signal_low",
                                          trend_sma=0, trail_atr=0.0, time_stop_days=10_000, exit_ma=10,
                                          partial_days=4, partial_frac=0.33),
    "episodic pivot, trail 20d SMA": dict(setup="episodic_pivot", entry_mode="stop_high", stop_mode="signal_low",
                                          trend_sma=0, trail_atr=0.0, time_stop_days=10_000, exit_ma=20,
                                          partial_days=4, partial_frac=0.33),
    "episodic pivot, above 200d only": dict(setup="episodic_pivot", entry_mode="stop_high", stop_mode="signal_low",
                                            trend_sma=200, trail_atr=0.0, time_stop_days=10_000, exit_ma=10,
                                            partial_days=4, partial_frac=0.33),
}


def summarize(prices, cfg) -> tuple[dict, pd.DataFrame]:
    res = run_backtest(prices, cfg)
    eq, tr = res.equity, res.trades
    row = {}
    for tag, mask in [("IS", eq.index < SPLIT), ("OOS", eq.index >= SPLIT)]:
        m = metrics(eq[mask])
        row[f"{tag}_cagr"], row[f"{tag}_maxdd"], row[f"{tag}_sharpe"] = m.get("cagr"), m.get("max_drawdown"), m.get("sharpe")
    row["trades"] = len(tr)
    row["win_rate"] = (tr.pnl > 0).mean() if len(tr) else np.nan
    row["exp_R"] = tr.r_multiple.mean() if len(tr) else np.nan
    row["avg_days"] = tr.days.mean() if len(tr) else np.nan
    return row, tr


def show(df: pd.DataFrame) -> str:
    d = df.copy()
    for c in d.columns:
        if "cagr" in c or "maxdd" in c or c == "win_rate":
            d[c] = d[c].map(lambda v: "   n/a" if pd.isna(v) else f"{v:6.1%}")
        elif c == "trades":
            d[c] = d[c].map(lambda v: f"{int(v):5d}")
        else:
            d[c] = d[c].map(lambda v: "  n/a" if pd.isna(v) else f"{v:5.2f}")
    return d.to_string()


def spy_row(spy: pd.Series) -> dict:
    row = {}
    for tag, s in [("IS", spy[spy.index < SPLIT]), ("OOS", spy[spy.index >= SPLIT])]:
        m = metrics(s)
        row[f"{tag}_cagr"], row[f"{tag}_maxdd"], row[f"{tag}_sharpe"] = m["cagr"], m["max_drawdown"], m["sharpe"]
    return row | {"trades": 0, "win_rate": np.nan, "exp_R": np.nan, "avg_days": np.nan}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", choices=["etfs", "stocks", "sp1500", "both"], default="both",
                    help="sp1500 = S&P 500+400+600 (~1,500 stocks; first download takes several minutes)")
    ap.add_argument("--only", default=None, help="run only presets whose name contains this text, e.g. 'episodic'")
    ap.add_argument("--setup", choices=["breakout", "rsi_pullback", "rsi_volume", "ma_cross", "episodic_pivot"])
    ap.add_argument("--rsi-len", type=int, default=14)
    ap.add_argument("--rsi-entry", type=float, default=30)
    ap.add_argument("--rsi-exit", type=float, default=70)
    ap.add_argument("--exit-sma", type=int, default=0)
    ap.add_argument("--fast", type=int, default=9)
    ap.add_argument("--slow", type=int, default=20)
    ap.add_argument("--vol-mult", type=float, default=1.5)
    ap.add_argument("--trend-sma", type=int, default=200, help="0 turns the uptrend filter off")
    ap.add_argument("--max-hold", type=int, default=10)
    ap.add_argument("--max-positions", type=int, default=5)
    ap.add_argument("--no-market-filter", action="store_true")
    a = ap.parse_args()

    base = Config(max_positions=a.max_positions, use_market_filter=not a.no_market_filter)
    if a.setup:
        custom = dict(setup=a.setup, rsi_len=a.rsi_len, rsi_entry=a.rsi_entry, rsi_exit=a.rsi_exit,
                      exit_sma=a.exit_sma, fast_sma=a.fast, slow_sma=a.slow, vol_mult=a.vol_mult,
                      trend_sma=a.trend_sma)
        if a.setup == "episodic_pivot":
            custom |= PRESETS["episodic pivot, trail 10d SMA"] | {"trend_sma": a.trend_sma}
        else:
            custom |= TREND if a.setup in ("breakout", "ma_cross") else (MR | {"max_hold": a.max_hold})
        presets = {f"custom {a.setup}": custom}
    else:
        presets = {k: v for k, v in PRESETS.items() if not a.only or a.only.lower() in k.lower()}

    universes = ["etfs", "stocks"] if a.universe == "both" else [a.universe]
    for u in universes:
        tickers = {"etfs": ETFS, "stocks": DEFAULT_UNIVERSE}.get(u) or sp1500()
        prices = load_prices(sorted(set(tickers) | {"SPY"}), start="2006-01-01" if u == "etfs" else "2012-01-01")
        rows = {"SPY buy & hold": spy_row(prices["SPY"]["Close"].loc["2007-01-01" if u == "etfs" else "2012-01-01":])}
        for name, kw in presets.items():
            row, tr = summarize(prices, replace(base, **kw))
            rows[name] = row
            if u in ("stocks", "sp1500") and len(tr):
                top = tr.groupby("ticker").pnl.sum().nlargest(5).index
                r2, _ = summarize({t: d for t, d in prices.items() if t not in top}, replace(base, **kw))
                rows[f"  ...minus top 5 ({', '.join(top)})"] = r2
        print(f"\n=== Universe: {u} ({len(prices) - 1} tickers), in-sample < {SPLIT.date()} <= out-of-sample ===")
        print(show(pd.DataFrame(rows).T))
    print("\nexp_R = average result per trade in units of initial risk. Judge on IS first; "
          "OOS only confirms. Fewer than ~100 trades is mostly noise.")


if __name__ == "__main__":
    main()
