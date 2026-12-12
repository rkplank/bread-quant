"""ETF momentum rotation backtest and the current signal.

Usage:
    python run_rotation.py                  # top 2, monthly, plus a robustness grid
    python run_rotation.py --top-n 1        # most aggressive: one ETF at a time
    python run_rotation.py --rebalance W    # weekly instead of monthly

In-sample is 2007-2019 (includes the 2008 crash), out-of-sample is 2020 onward.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd

from bread.backtest import metrics
from bread.data import load_prices
from bread.rotation import RotationConfig, run_rotation, scores

# Broad building blocks, not hand-picked winners: US sectors, size, international,
# bonds, gold, and cash. (XLRE starts 2015 and XLC 2018; they join when they exist.)
ETFS = [
    "XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC",
    "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "GLD", "BIL",
]
SPLIT = pd.Timestamp("2020-01-01")
RESULTS = Path(__file__).resolve().parent / "results"


def block(eq: pd.Series) -> dict:
    out = {}
    for tag, e in [("full", eq), ("IS", eq[eq.index < SPLIT]), ("OOS", eq[eq.index >= SPLIT])]:
        m = metrics(e)
        out[f"{tag}_cagr"], out[f"{tag}_maxdd"], out[f"{tag}_sharpe"] = m["cagr"], m["max_drawdown"], m["sharpe"]
    return out


def show(df: pd.DataFrame) -> str:
    d = df.copy()
    for c in d.columns:
        d[c] = d[c].map(lambda v: f"{v:6.2f}" if "sharpe" in c else f"{v:6.1%}")
    return d.to_string()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-n", type=int, default=2)
    ap.add_argument("--rebalance", default="M", choices=["M", "W"])
    ap.add_argument("--start", default="2006-01-01")
    ap.add_argument("--no-grid", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()

    prices = load_prices(sorted(set(ETFS) | {"SPY"}), start=a.start, refresh=a.refresh)
    spy = prices.pop("SPY")
    cfg = RotationConfig(top_n=a.top_n, rebalance=a.rebalance)
    eq, holdings, _ = run_rotation(prices, cfg)
    spy_eq = spy["Close"].reindex(eq.index).ffill()
    spy_eq = spy_eq / spy_eq.dropna().iloc[0] * cfg.start_equity

    print(f"Rotation: top {cfg.top_n}, rebalance {cfg.rebalance}, {eq.index[0].date()} to {eq.index[-1].date()}")
    print(show(pd.DataFrame({"rotation": block(eq), "SPY": block(spy_eq)}).T))

    yr = pd.DataFrame({"rotation": eq.resample("YE").last(), "SPY": spy_eq.resample("YE").last()})
    yr = yr.pct_change().fillna(yr.iloc[0] / cfg.start_equity - 1)
    print("\nYear by year:")
    for y, r in yr.iterrows():
        print(f"  {y.year}: {r.rotation:7.1%}   SPY {r.SPY:7.1%}")

    if not a.no_grid:
        print("\nRobustness grid (pick settings on IS columns only):")
        grid = {}
        for n in (1, 2, 3, 4):
            for lb in [(1, 3, 6, 12), (3, 6, 12), (6,), (12,)]:
                for reb in ("M", "W"):
                    c = replace(cfg, top_n=n, lookback_months=lb, rebalance=reb)
                    e, _, _ = run_rotation(prices, c)
                    grid[f"top{n} lb{'/'.join(map(str, lb))} {reb}"] = block(e)
        g = pd.DataFrame(grid).T
        print(show(g[["IS_cagr", "IS_maxdd", "IS_sharpe", "OOS_cagr", "OOS_maxdd", "OOS_sharpe"]]))
        print(f"\n  Settings beating SPY Sharpe: IS {(g.IS_sharpe > block(spy_eq)['IS_sharpe']).mean():.0%}, "
              f"OOS {(g.OOS_sharpe > block(spy_eq)['OOS_sharpe']).mean():.0%}")

    # Current signal: what the rule would hold if you rebalanced at the latest close.
    close = pd.DataFrame({t: df["Close"] for t, df in prices.items()})
    sc = scores(close, cfg).iloc[-1]
    sma = close.rolling(cfg.trend_sma).mean().iloc[-1]
    table = pd.DataFrame({"score": sc, "above_200d": close.iloc[-1] > sma}).sort_values("score", ascending=False)
    cash_score = sc.get(cfg.cash, 0.0)
    eligible = table[(table.index != cfg.cash) & table.above_200d & (table.score > cash_score)]
    picks = list(eligible.index[: cfg.top_n])
    print(f"\nSignal as of {close.index[-1].date()} (act at the month-end rebalance):")
    print(table.assign(score=table.score.map(lambda v: f"{v:6.1%}")).to_string())
    slots = cfg.top_n - len(picks)
    print(f"  -> Hold: {', '.join(picks) if picks else 'none'}"
          + (f" + {slots}/{cfg.top_n} in {cfg.cash}" if slots else "")
          + f"  (each {1 / cfg.top_n:.0%})")
    last = list(holdings.items())[-1]
    print(f"  Last executed rebalance {last[0].date()}: {last[1]}")

    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame({"rotation": eq, "spy": spy_eq}).to_csv(RESULTS / "rotation_equity.csv")


if __name__ == "__main__":
    main()
