"""Roth "engine": hold Nasdaq-100 exposure (1x, 2x or 3x) only while the trend is up.

Rule: at each check (daily or weekly close), if QQQ is above its N-day SMA, hold the
risk asset; otherwise hold the safe asset (IEF, or BIL if --safe BIL). Trades at the next open.
A band (--band 0.02) adds hysteresis: get out below SMA x (1 - band), get back in above
SMA x (1 + band), which cuts whipsaw trades.

2x and 3x are SYNTHETIC: rebuilt from QQQ's daily moves (x2 / x3, minus ~1%/yr fees),
so the test can include the 2000-2002 dot-com crash (-83% for QQQ; a 3x fund would
have been wiped out). Real funds: QLD (2x), TQQQ (3x).

Usage:
    python run_trend_leverage.py
    python run_trend_leverage.py --sma 200 --band 0.02 --check W
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd

from bread.backtest import metrics
from bread.data import load_prices
from bread.rotation import simulate_weights

SPLIT = pd.Timestamp("2015-01-01")   # in-sample 2000-2014 (two crashes), out-of-sample 2015+


def synthetic_leveraged(df: pd.DataFrame, lev: float, fee: float = 0.01) -> pd.DataFrame:
    """Daily-rebalanced leveraged version of df, with open prices so next-open fills still work."""
    c = df["Close"]
    daily_fee = fee / 252
    r_close = c.pct_change().fillna(0)
    r_night = (df["Open"] / c.shift(1) - 1).fillna(0)
    lc = 100 * (1 + lev * r_close - daily_fee).clip(lower=0).cumprod()
    lo = lc.shift(1).fillna(100) * (1 + lev * r_night).clip(lower=0)
    return pd.DataFrame({"Open": lo, "High": np.maximum(lo, lc), "Low": np.minimum(lo, lc),
                         "Close": lc, "Volume": df["Volume"]})


@dataclass
class Rule:
    sma: int = 200
    band: float = 0.0
    check: str = "D"   # D daily, W weekly


def trend_weights(signal_close: pd.Series, risk: str, safe: str, rule: Rule) -> pd.DataFrame:
    sma = signal_close.rolling(rule.sma, min_periods=rule.sma).mean()
    on, state, rows = signal_close.index, False, {}
    if rule.check == "W":
        p = pd.Series(on.to_period("W"), index=on)
        on = on[p != p.shift(-1)]
    for d in on:
        if not np.isfinite(sma.get(d, np.nan)):
            continue
        px, m = signal_close[d], sma[d]
        if state and px < m * (1 - rule.band):
            state = False
        elif not state and px > m * (1 + rule.band):
            state = True
        rows[d] = {risk: 1.0 if state else 0.0, safe: 0.0 if state else 1.0}
    return pd.DataFrame(rows).T


def block(eq: pd.Series) -> dict:
    out = {}
    for tag, e in [("full", eq), ("IS", eq[eq.index < SPLIT]), ("OOS", eq[eq.index >= SPLIT])]:
        m = metrics(e)
        out[f"{tag}_cagr"], out[f"{tag}_maxdd"], out[f"{tag}_sharpe"] = m.get("cagr"), m.get("max_drawdown"), m.get("sharpe")
    return out


def show(df: pd.DataFrame) -> str:
    d = df.copy()
    for c in d.columns:
        d[c] = d[c].map(lambda v: "   n/a" if v is None or pd.isna(v)
                        else (f"{v:6.2f}" if ("sharpe" in c or "switch" in c) else f"{v:7.1%}"))
    return d.to_string()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sma", type=int, default=200)
    ap.add_argument("--band", type=float, default=0.0)
    ap.add_argument("--check", choices=["D", "W"], default="D")
    ap.add_argument("--safe", default="IEF")
    ap.add_argument("--start", default="1999-03-10")
    a = ap.parse_args()

    raw = load_prices(["QQQ", "SPY", a.safe, "BIL"], start=a.start)
    qqq = raw["QQQ"]
    safe = raw[a.safe]
    universe = {"QQQ": qqq, "QQQx2": synthetic_leveraged(qqq, 2), "QQQx3": synthetic_leveraged(qqq, 3), a.safe: safe}
    # Rebuild the safe asset from its returns; before it existed it earns 0% (cash).
    universe[a.safe] = synthetic_leveraged(safe.reindex(qqq.index), 1, fee=0.0)

    rule = Rule(a.sma, a.band, a.check)
    rows, curves = {}, {}
    for name in ["QQQ", "QQQx2", "QQQx3"]:
        bh = universe[name]["Close"] / universe[name]["Close"].iloc[0] * 10_000
        rows[f"{name} buy & hold"] = block(bh)
        tw = trend_weights(qqq["Close"], name, a.safe, rule)
        eq, hold = simulate_weights(universe, tw)
        rows[f"{name} + trend filter"] = block(eq)
        curves[name] = (eq, hold)
    # Blends: a buy-and-hold QQQ core that never sells, plus a 2x sleeve that only runs
    # while the trend is up (in IEF otherwise). Exposure: core + 2 x sleeve when on.
    base_tw = trend_weights(qqq["Close"], "QQQx2", a.safe, rule)
    for core in (0.5, 0.7):
        tw = base_tw * (1 - core)
        tw["QQQ"] = core
        eq, hold = simulate_weights(universe, tw)
        rows[f"{core:.0%} QQQ hold + {1 - core:.0%} 2x filtered"] = block(eq)
    spy = raw["SPY"]["Close"].loc[qqq.index[0]:]
    rows["SPY buy & hold"] = block(spy / spy.iloc[0] * 10_000)

    print(f"Trend filter: QQQ vs {a.sma}-day SMA, band {a.band:.0%}, checked {'daily' if a.check == 'D' else 'weekly'}, "
          f"safe asset {a.safe}. In-sample {qqq.index[0].year}-2014, out-of-sample 2015+.")
    print(show(pd.DataFrame(rows).T))

    eq2, hold2 = curves["QQQx2"]
    switches = len(hold2)
    years = (eq2.index[-1] - eq2.index[0]).days / 365.25
    print(f"\nSwitches: {switches} in {years:.0f} years (~{switches / years:.1f}/yr)")

    print("\nYear by year (2x + filter vs QQQ buy & hold):")
    y2 = eq2.resample("YE").last().pct_change()
    yq = qqq["Close"].resample("YE").last().pct_change()
    for y in y2.index[1:]:
        print(f"  {y.year}: {y2[y]:7.1%}   QQQ {yq.get(y, np.nan):7.1%}")

    print("\nRobustness grid for 2x + filter (decide on IS columns):")
    grid = {}
    for sma in (100, 150, 200, 250):
        for band in (0.0, 0.02):
            for chk in ("D", "W"):
                tw = trend_weights(qqq["Close"], "QQQx2", a.safe, Rule(sma, band, chk))
                e, h = simulate_weights(universe, tw)
                grid[f"sma{sma} band{band:.0%} {chk}"] = block(e) | {"switches/yr": len(h) / years}
    g = pd.DataFrame(grid).T
    print(show(g[["IS_cagr", "IS_maxdd", "IS_sharpe", "OOS_cagr", "OOS_maxdd", "OOS_sharpe", "switches/yr"]]))

    c, m = qqq["Close"], qqq["Close"].rolling(a.sma).mean()
    state = "RISK ON (hold the leveraged fund)" if c.iloc[-1] > m.iloc[-1] else f"RISK OFF (hold {a.safe})"
    print(f"\nSignal as of {c.index[-1].date()}: QQQ {c.iloc[-1]:.2f} vs {a.sma}-day SMA {m.iloc[-1]:.2f} "
          f"({c.iloc[-1] / m.iloc[-1] - 1:+.1%}) -> {state}")


if __name__ == "__main__":
    main()
