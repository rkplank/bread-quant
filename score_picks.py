"""Score every pick in tracker/picks.csv against SPY.

Add a row each time ZipTrader (or anyone, including you) calls a stock:
    date,ticker,source,direction,thesis,link
    2026-12-15,SENS,ZipTrader,long,Eversense 365 + twiist rollout,https://youtube.com/...
`date` is when the call was made. Entry is assumed at the next day's open,
so the score is what you could actually have gotten.

Usage:  python score_picks.py [--source ZipTrader]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from bread.data import load_prices

HORIZONS = [5, 20, 60, 120]  # trading days
PICKS = Path(__file__).resolve().parent / "tracker" / "picks.csv"


def score(picks: pd.DataFrame, prices: dict[str, pd.DataFrame], bench: str = "SPY") -> pd.DataFrame:
    rows = []
    b = prices[bench]
    for _, p in picks.iterrows():
        t = p.ticker.upper()
        if t not in prices:
            continue
        df = prices[t]
        after = df.index[df.index > pd.Timestamp(p.date)]
        if len(after) == 0:
            continue
        i0 = df.index.get_loc(after[0])
        entry = df["Open"].iloc[i0]
        b_i0 = b.index.searchsorted(after[0])
        b_entry = b["Open"].iloc[b_i0]
        sign = -1 if str(p.get("direction", "long")).lower() == "short" else 1
        tag = str(p.get("thesis", "")).split(" ")[0]
        r = {"date": p.date, "ticker": t, "source": p.source,
             "tag": tag if tag in ("MAIN", "SIDE") else "", "entry": round(entry, 2)}
        for h in HORIZONS:
            if i0 + h < len(df) and b_i0 + h < len(b):
                ret = sign * (df["Close"].iloc[i0 + h] / entry - 1)
                bret = b["Close"].iloc[b_i0 + h] / b_entry - 1
                r[f"ret_{h}d"] = ret
                r[f"vs_spy_{h}d"] = ret - bret
        window = df["Low"].iloc[i0 : i0 + 21]
        r["worst_dip_20d"] = window.min() / entry - 1
        rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=None)
    a = ap.parse_args()
    picks = pd.read_csv(PICKS)
    if a.source:
        picks = picks[picks.source.str.lower() == a.source.lower()]
    if picks.empty:
        print("No picks yet. Add rows to tracker/picks.csv")
        return
    tickers = sorted(set(picks.ticker.str.upper()) | {"SPY"})
    prices = load_prices(tickers, start="2012-01-01", refresh=True)
    s = score(picks, prices)
    pd.set_option("display.width", 200)
    print(s.round(3).to_string(index=False))
    groups = [("all", s)] + [(f"{src} {tag or 'untagged'}", g) for (src, tag), g in s.groupby(["source", "tag"])]
    for name, g in groups:
        print(f"\nSummary: {name} (only picks old enough for each horizon):")
        for h in HORIZONS:
            c = f"vs_spy_{h}d"
            if c in g and g[c].notna().any():
                v = g[c].dropna()
                print(f"  {h:>3}d: n={len(v):>3}  beat SPY {(v > 0).mean():.0%}  "
                      f"avg excess {v.mean():+.1%}  median {v.median():+.1%}")


if __name__ == "__main__":
    main()
