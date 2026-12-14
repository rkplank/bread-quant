"""Live scorecard for the volatility radar: did last night's list actually move tomorrow?

It reads tracker/iv_log.csv (written by `python vol_radar.py --log-iv 100`), which records each
night's top names with their predicted range. After the next session closes it compares:
  - predicted vs actual next-day range (true range incl. the gap, % of the prior close)
  - the top picks' actual range vs the average S&P 1500 stock that day ("lift")
  - how many picks landed in that day's top 10% of movers (random = 10%)
The backtest says lift ~2.3-2.6x and ~70-78% in the top decile. If live numbers stay far
below that for a few weeks, the model isn't working live.

Usage:  python radar_score.py [--top 25]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bread.data import load_prices
from bread.universe import sp1500
from vol_radar import panels

LOG = Path(__file__).resolve().parent / "tracker" / "iv_log.csv"


def score(log: pd.DataFrame, p: dict[str, pd.DataFrame], top: int) -> pd.DataFrame:
    nxt = p["next_range_pct"]
    eligible = p["dollar_vol"] >= 20e6
    rows = []
    for d, g in log.groupby("date"):
        d = pd.Timestamp(d)
        if d not in nxt.index:
            continue
        day = nxt.loc[d].where(eligible.loc[d]).dropna()
        if day.empty:                                     # next session not closed yet
            continue
        g = g.sort_values("radar_rank").head(top)
        got = nxt.loc[d].reindex(g["ticker"]).dropna()
        if got.empty:
            continue
        cut = day.quantile(0.9)
        rows.append({
            "radar_date": d.date(), "picks": len(got),
            "pred_range": g.set_index("ticker")["exp_1d"].reindex(got.index).mean(),
            "actual_range": got.mean(), "avg_stock": day.mean(),
            "lift": got.mean() / day.mean(), "in_top10%": (got >= cut).mean(),
            "best": f"{got.idxmax()} {got.max():.1%}",
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()
    if not LOG.exists():
        print("No tracker/iv_log.csv yet. Each evening run:  python vol_radar.py --log-iv 100")
        return
    log = pd.read_csv(LOG, dtype={"date": str})
    start = (pd.Timestamp(log["date"].min()) - pd.Timedelta(days=60)).strftime("%Y-%m-%d")
    p = panels(load_prices(sp1500(), start=start))
    df = score(log, p, a.top)
    if df.empty:
        print("Nothing to score yet: the session after the first logged list hasn't closed.")
        return
    pd.set_option("display.width", 200)
    print(df.to_string(index=False, formatters={
        "pred_range": "{:.1%}".format, "actual_range": "{:.1%}".format, "avg_stock": "{:.1%}".format,
        "lift": "{:.2f}x".format, "in_top10%": "{:.0%}".format}))
    print(f"\nAll days: lift {df['lift'].mean():.2f}x, in top 10% {df['in_top10%'].mean():.0%} "
          f"(backtest: ~2.3-2.6x, ~70-78%). {len(df)} day(s) scored; judge after 10-20.")


if __name__ == "__main__":
    main()
