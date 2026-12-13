"""Does knowing "earnings tonight" improve the volatility radar?

Downloads every S&P 1500 company's earnings-release dates from SEC EDGAR (8-K Item 2.02,
free, cached after the first run), then measures on 2012-2019 (fit) and 2020+ (honest test):

1. How much bigger tomorrow's range is when a stock reports tonight (vs. its usual ATR%).
2. Whether "ATR% x earnings multiplier" beats plain ATR% at picking tomorrow's biggest movers.
   The multiplier is the only fitted number, and it's fitted on 2012-2019 only.

Usage (PowerShell, once per session):
    $env:SEC_USER_AGENT = "bread-quant your-email@example.com"
    python earnings_check.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from bread.data import load_prices
from bread.earnings import EARN_DIR, earnings_panel, to_eastern
from bread.universe import sp1500
from vol_radar import SPLIT, evaluate, panels


def timestamp_sanity() -> None:
    """After conversion to Eastern, most earnings 8-Ks should land ~16:00-17:00 or ~06:00-08:00."""
    stamps = []
    for f in EARN_DIR.glob("*.csv"):
        if not f.name.startswith("_"):
            stamps += pd.read_csv(f, usecols=["accepted"])["accepted"].tolist()
    h = to_eastern(stamps).dt.hour.dropna()
    pre, post, mid = h.between(4, 9).mean(), h.between(16, 19).mean(), h.between(10, 15).mean()
    print(f"Filings: {len(h):,}. Eastern time: pre-open (4-9h) {pre:.0%}, after close (16-19h) {post:.0%}, "
          f"midday (10-15h) {mid:.0%}")
    if mid > max(pre, post):
        print("WARNING: most filings land midday, which suggests a time-zone problem. Tell Claude.")


def main() -> None:
    tickers = sp1500()
    prices = load_prices(tickers, start="2012-01-01")
    p = panels(prices)
    eligible = (p["dollar_vol"] >= 20e6) & (p["close"] >= 5.0)
    earn = earnings_panel(list(p["close"].columns), p["close"].index).reindex_like(p["close"]).fillna(False)
    timestamp_sanity()

    atr, y = p["atr_pct"].where(eligible), p["next_range_pct"].where(eligible)
    ratio = y / atr
    is_dates = p["close"].index[(p["close"].index < SPLIT)][300:]
    oos_dates = p["close"].index[p["close"].index >= SPLIT][:-1]

    print("\n1) Tomorrow's range vs. usual ATR%, on earnings evenings vs. other evenings")
    rows = {}
    for tag, d in [("IS 2012-19", is_dates), ("OOS 2020+", oos_dates)]:
        e, r = earn.loc[d].astype(bool), ratio.loc[d]
        rows[tag] = {
            "earnings events": int(e.where(eligible.loc[d]).sum().sum()),
            "range/ATR, earnings": np.nanmedian(r.where(e).to_numpy()),
            "range/ATR, other days": np.nanmedian(r.where(~e).to_numpy()),
            "share of day's top-10% movers that had earnings": _share_top_movers(y.loc[d], e),
        }
    print(pd.DataFrame(rows).T.to_string(float_format="{:.2f}".format))

    mult = float(np.nanmedian(ratio.loc[is_dates].where(earn.loc[is_dates]).to_numpy())
                 / np.nanmedian(ratio.loc[is_dates].where(~earn.loc[is_dates]).to_numpy()))
    boosted = atr * np.where(earn, mult, 1.0)
    print(f"\n2) Picking the top 25 movers. Earnings multiplier fitted on 2012-19: {mult:.2f}x")
    res = {}
    for name, s in [("ATR% alone", atr), ("ATR% x earnings", boosted)]:
        for tag, d in [("IS 2012-19", is_dates), ("OOS 2020+", oos_dates)]:
            res[f"{name} | {tag}"] = evaluate(s, y, 25, d)
    df = pd.DataFrame(res).T
    print(df.to_string(formatters={
        "rank_corr (IC)": "{:.2f}".format, "top25_next_range": "{:.1%}".format,
        "avg_stock_next_range": "{:.1%}".format, "lift": "{:.2f}x".format,
        "top25_in_top10%": "{:.0%}".format, "days": "{:.0f}".format}))
    print("\nEarnings help if 'ATR% x earnings' beats 'ATR% alone' in the OOS rows.")


def _share_top_movers(y: pd.DataFrame, e: pd.DataFrame) -> float:
    top = y.ge(y.quantile(0.9, axis=1), axis=0)
    return float((top & e).sum().sum() / max(top.sum().sum(), 1))


if __name__ == "__main__":
    main()
