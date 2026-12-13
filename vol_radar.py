"""Volatility radar: which stocks are likely to move the most tomorrow?

Direction is hard to predict; the SIZE of moves is not. Volatility clusters (big days follow
big days), and it spikes around catalysts. This ranks the S&P 1500 each evening by expected
next-day range using only information known at today's close:

  atr_pct      14-day ATR as % of price           (how much it normally moves)
  range_exp    today's range / ATR                (range expansion: something happened)
  rvol         today's volume / 20-day average    (attention)
  vol_regime   5-day vs 60-day volatility         (is volatility rising?)
  abs_move     |today's close-to-close move| / ATR

Score = equal-weight average of the cross-sectional ranks (no fitted weights, so nothing to
overfit). The test compares it with simply sorting by ATR%.

Usage:
    python vol_radar.py --test          # does the ranking actually predict big movers?
    python vol_radar.py                 # tonight's list for tomorrow (run after the close)
    python vol_radar.py --top 30 --earnings   # also look up next earnings dates for the list
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from bread.data import load_prices
from bread.universe import sp1500

FEATURES = ["atr_pct", "range_exp", "rvol", "vol_regime", "abs_move"]
SPLIT = pd.Timestamp("2020-01-01")


def panels(prices: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    f = {k: pd.DataFrame({t: d[k] for t, d in prices.items()}).sort_index() for k in ("Open", "High", "Low", "Close", "Volume")}
    c, h, l, v = f["Close"], f["High"], f["Low"], f["Volume"]
    pc = c.shift(1)
    tr = np.maximum(h - l, np.maximum((h - pc).abs(), (l - pc).abs()))
    atr = tr.rolling(14, min_periods=14).mean()
    ret = c.pct_change()
    out = {
        "close": c, "tr": tr, "atr": atr,
        "atr_pct": atr / c,
        "range_exp": (h - l) / atr,
        "rvol": v / v.rolling(20, min_periods=20).mean().shift(1),
        "vol_regime": ret.rolling(5).std() / ret.rolling(60).std(),
        "abs_move": ret.abs() * c / atr,
        "dollar_vol": (c * v).rolling(20).mean(),
    }
    # Target: tomorrow's true range as % of today's close (what a trader feels).
    out["next_range_pct"] = tr.shift(-1) / c
    return out


def score(p: dict[str, pd.DataFrame], eligible: pd.DataFrame) -> pd.DataFrame:
    ranks = [p[k].where(eligible).rank(axis=1, pct=True) for k in FEATURES]
    return sum(ranks) / len(ranks)


def evaluate(sc: pd.DataFrame, target: pd.DataFrame, top: int, mask_dates) -> dict:
    sc, target = sc.loc[mask_dates], target.loc[mask_dates]
    ic = sc.rank(axis=1).corrwith(target.rank(axis=1), axis=1, method="pearson").dropna()
    top_mean, all_mean, hit = [], [], []
    for d in sc.index:
        s, y = sc.loc[d].dropna(), target.loc[d].dropna()
        common = s.index.intersection(y.index)
        if len(common) < 200:
            continue
        s, y = s[common], y[common]
        picks = s.nlargest(top).index
        top_mean.append(y[picks].mean())
        all_mean.append(y.mean())
        hit.append((y[picks] >= y.quantile(0.9)).mean())
    return {
        "days": len(top_mean), "rank_corr (IC)": ic.mean(),
        f"top{top}_next_range": np.mean(top_mean), "avg_stock_next_range": np.mean(all_mean),
        "lift": np.mean(top_mean) / np.mean(all_mean),
        f"top{top}_in_top10%": np.mean(hit),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--min-dollar-vol", type=float, default=20e6)
    ap.add_argument("--min-price", type=float, default=5.0)
    ap.add_argument("--earnings", action="store_true", help="look up next earnings dates (slower)")
    a = ap.parse_args()

    prices = load_prices(sp1500(), start="2012-01-01")
    p = panels(prices)
    eligible = (p["dollar_vol"] >= a.min_dollar_vol) & (p["close"] >= a.min_price)
    sc = score(p, eligible)

    if a.test:
        y = p["next_range_pct"].where(eligible)
        rows = {}
        for name, s in [("radar score", sc), ("ATR% alone", p["atr_pct"].where(eligible))]:
            for tag, dates in [("IS 2012-19", sc.index[(sc.index < SPLIT)][300:]), ("OOS 2020+", sc.index[sc.index >= SPLIT][:-1])]:
                rows[f"{name} | {tag}"] = evaluate(s, y, a.top, dates)
        df = pd.DataFrame(rows).T
        print(df.to_string(formatters={
            "rank_corr (IC)": "{:.2f}".format, f"top{a.top}_next_range": "{:.1%}".format,
            "avg_stock_next_range": "{:.1%}".format, "lift": "{:.2f}x".format,
            f"top{a.top}_in_top10%": "{:.0%}".format, "days": "{:.0f}".format}))
        print("\nlift = how much bigger the top picks' next-day range was than the average stock's.\n"
              "top_in_top10% = share of picks that landed in the day's top 10% of movers (random = 10%).\n"
              "The radar must beat 'ATR% alone' to be worth more than a simple volatility sort.")
        return

    last = sc.index[-1]
    s = sc.loc[last].dropna().nlargest(a.top)
    out = pd.DataFrame({
        "score": s.round(2),
        "price": p["close"].loc[last, s.index].round(2),
        "ATR%": (p["atr_pct"].loc[last, s.index] * 100).round(1),
        "today_range/ATR": p["range_exp"].loc[last, s.index].round(1),
        "rvol": p["rvol"].loc[last, s.index].round(1),
        "today_move": (p["close"].loc[last, s.index] / p["close"].shift(1).loc[last, s.index] - 1).map("{:+.1%}".format),
    })
    if a.earnings:
        import yfinance as yf
        dates = {}
        for t in out.index:
            try:
                ed = yf.Ticker(t).get_earnings_dates(limit=4)
                fut = ed.index[ed.index.tz_convert(None) >= last] if ed is not None else []
                dates[t] = str(min(fut).date()) if len(fut) else ""
            except Exception:
                dates[t] = "?"
        out["next_earnings"] = pd.Series(dates)
    pd.set_option("display.width", 200)
    print(f"Volatility radar for the session after {last.date()} (top {a.top} expected movers):")
    print(out.to_string())
    print("\nThese are expected to MOVE, not to go up. Direction and timing come from the morning plan:"
          " in_play.py at 9:36, then your chart (VWAP, opening range, EMAs) and a plan card.")


if __name__ == "__main__":
    main()
