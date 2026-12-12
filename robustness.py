"""Is the backtest edge real, or a few lucky hindsight picks? Takes ~3-5 minutes.

Checks:
  1. Worst drawdown: when it happened and how long it took to recover.
  2. Remove the biggest winners: does the strategy still beat SPY without them?
  3. Random half-universes: 20 runs on random halves of the ticker list.
     If results swing wildly, they depend on which stocks you happened to pick.
  4. Parameter neighbors: nudge one rule at a time. A real edge degrades gently;
     an overfit one falls off a cliff. Judge on IN-SAMPLE columns only.

Usage:  python robustness.py [--seed 1]
"""
from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np
import pandas as pd

from bread.backtest import Config, metrics, run_backtest
from bread.data import load_prices
from run_backtest import DEFAULT_UNIVERSE

SPLIT = pd.Timestamp("2020-01-01")


def summarize(prices, cfg) -> dict:
    res = run_backtest(prices, cfg)
    eq, tr = res.equity, res.trades
    row = {}
    for tag, e in [("full", eq), ("IS", eq[eq.index < SPLIT]), ("OOS", eq[eq.index >= SPLIT])]:
        m = metrics(e)
        row[f"{tag}_cagr"] = m.get("cagr", np.nan)
        row[f"{tag}_maxdd"] = m.get("max_drawdown", np.nan)
    row["trades"] = len(tr)
    row["exp_R"] = tr.r_multiple.mean() if len(tr) else np.nan
    return row, res


def pct_table(df: pd.DataFrame) -> str:
    out = df.copy()
    for c in out.columns:
        if "cagr" in c or "maxdd" in c:
            out[c] = out[c].map(lambda v: f"{v:6.1%}")
        elif c == "exp_R":
            out[c] = out[c].map(lambda v: f"{v:5.2f}")
    return out.to_string()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    base_cfg = Config()
    prices = load_prices(sorted(set(DEFAULT_UNIVERSE) | {base_cfg.market}))
    spy = prices["SPY"]["Close"]
    spy_rows = {}
    for tag, s in [("full", spy), ("IS", spy[spy.index < SPLIT]), ("OOS", spy[spy.index >= SPLIT])]:
        m = metrics(s.loc["2012-01-01":])
        spy_rows[f"{tag}_cagr"], spy_rows[f"{tag}_maxdd"] = m["cagr"], m["max_drawdown"]

    base, res = summarize(prices, base_cfg)

    # 1. Drawdown anatomy
    eq = res.equity
    dd = eq / eq.cummax() - 1
    trough = dd.idxmin()
    peak = eq.loc[:trough].idxmax()
    rec = eq.loc[trough:][eq.loc[trough:] >= eq.loc[peak]]
    recovered = rec.index[0].date() if len(rec) else "not yet"
    print("=== 1. Worst drawdown ===")
    print(f"  {dd.min():.1%}: peak {peak.date()} -> trough {trough.date()} -> recovered {recovered}")
    yearly = eq.resample("YE").last().pct_change()
    yearly.iloc[0] = eq.resample("YE").last().iloc[0] / eq.iloc[0] - 1
    spy_y = spy.reindex(eq.index).ffill().resample("YE").last()
    spy_yr = spy_y.pct_change(); spy_yr.iloc[0] = spy_y.iloc[0] / spy.reindex(eq.index).ffill().iloc[0] - 1
    print("  Year-by-year (strategy vs SPY):")
    for y, v in yearly.items():
        print(f"    {y.year}: {v:7.1%}   SPY {spy_yr.loc[y]:7.1%}")

    # 2. Remove top winners
    print("\n=== 2. Without the biggest winners ===")
    top = res.trades.groupby("ticker").pnl.sum().sort_values(ascending=False).index.tolist()
    rows = {"baseline": base, "SPY": spy_rows}
    for n in (1, 3, 5, 10):
        drop = set(top[:n])
        p = {t: d for t, d in prices.items() if t not in drop}
        rows[f"minus top {n}"], _ = summarize(p, base_cfg)
    print(f"  Top 10 by P&L: {', '.join(top[:10])}")
    print(pct_table(pd.DataFrame(rows).T))

    # 3. Random half universes
    print("\n=== 3. Random half-universes (20 runs) ===")
    names = [t for t in prices if t != "SPY"]
    runs = []
    for _ in range(20):
        pick = set(rng.choice(names, size=len(names) // 2, replace=False)) | {"SPY"}
        r, _ = summarize({t: prices[t] for t in pick}, base_cfg)
        runs.append(r)
    rd = pd.DataFrame(runs)
    q = rd.quantile([0.1, 0.5, 0.9]).rename(index={0.1: "10th pct", 0.5: "median", 0.9: "90th pct"})
    print(pct_table(q))
    print(f"  Runs beating SPY CAGR: full {(rd.full_cagr > spy_rows['full_cagr']).mean():.0%}, "
          f"IS {(rd.IS_cagr > spy_rows['IS_cagr']).mean():.0%}, OOS {(rd.OOS_cagr > spy_rows['OOS_cagr']).mean():.0%}")

    # 4. Parameter neighbors
    print("\n=== 4. Parameter neighbors (decide on IS columns only) ===")
    variants = {
        "baseline": {},
        "time_stop 5": {"time_stop_days": 5}, "time_stop 15": {"time_stop_days": 15},
        "time_stop 20": {"time_stop_days": 20}, "no time stop": {"time_stop_days": 10_000},
        "stop 1.5 ATR": {"stop_atr": 1.5}, "stop 3 ATR": {"stop_atr": 3.0},
        "trail 2 ATR": {"trail_atr": 2.0}, "trail 4 ATR": {"trail_atr": 4.0},
        "breakout 50d": {"breakout_days": 50},
        "risk 2%": {"risk_per_trade": 0.02}, "risk 4%": {"risk_per_trade": 0.04},
        "3 positions": {"max_positions": 3}, "8 positions": {"max_positions": 8, "max_position_pct": 0.20},
        "no market filter": {"use_market_filter": False},
    }
    rows = {}
    for name, kw in variants.items():
        rows[name], _ = summarize(prices, replace(base_cfg, **kw))
    print(pct_table(pd.DataFrame(rows).T))


if __name__ == "__main__":
    main()
