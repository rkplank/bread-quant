"""Score every pick in tracker/picks.csv against SPY, QQQ and SMH.

Add a row each time ZipTrader (or anyone, including you) calls a stock:
    date,ticker,source,direction,thesis,link
    2026-12-15,SENS,ZipTrader,long,Eversense 365 + twiist rollout,https://youtube.com/...
`date` is when the call was made. Entry is assumed at the next day's open,
so the score is what you could actually have gotten.

Beating SPY is an easy bar for high-beta AI names in a rising market. The fairer question is
whether a pick beat simply holding QQQ (Nasdaq 100) or SMH (semiconductors) over the same days.
If it doesn't, you'd have had the same ride with less single-stock risk from the ETF.

Usage:  python score_picks.py [--source ZipTrader] [--bench SPY QQQ SMH]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from bread.data import load_prices

HORIZONS = [5, 20, 60, 120]  # trading days
PICKS = Path(__file__).resolve().parent / "tracker" / "picks.csv"


def score(picks: pd.DataFrame, prices: dict[str, pd.DataFrame], bench="SPY") -> pd.DataFrame:
    benches = [bench] if isinstance(bench, str) else list(bench)
    rows = []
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
        sign = -1 if str(p.get("direction", "long")).lower() == "short" else 1
        tag = str(p.get("thesis", "")).split(" ")[0]
        r = {"date": p.date, "ticker": t, "source": p.source,
             "tag": tag if tag in ("MAIN", "SIDE") else "", "entry": round(entry, 2)}
        for h in HORIZONS:
            if i0 + h >= len(df):
                continue
            ret = sign * (df["Close"].iloc[i0 + h] / entry - 1)
            r[f"ret_{h}d"] = ret
            for bn in benches:
                b = prices.get(bn)
                if b is None:
                    continue
                b_i0 = b.index.searchsorted(after[0])
                if b_i0 + h < len(b):
                    bret = b["Close"].iloc[b_i0 + h] / b["Open"].iloc[b_i0] - 1
                    r[f"vs_{bn.lower()}_{h}d"] = ret - bret
        window = df["Low"].iloc[i0 : i0 + 21]
        r["worst_dip_20d"] = window.min() / entry - 1
        rows.append(r)
    return pd.DataFrame(rows)


def summarize(s: pd.DataFrame, benches: list[str]) -> list[str]:
    """One line per group and horizon: n, then beat-% and average excess vs each benchmark."""
    lines = []
    groups = [("all", s)] + [(f"{src} {tag or 'untagged'}", g) for (src, tag), g in s.groupby(["source", "tag"])]
    for name, g in groups:
        lines.append(f"\n{name}  (only picks old enough for each horizon)")
        for h in HORIZONS:
            parts = []
            n = 0
            for bn in benches:
                c = f"vs_{bn.lower()}_{h}d"
                if c in g and g[c].notna().any():
                    v = g[c].dropna()
                    n = max(n, len(v))
                    parts.append(f"vs {bn}: beat {(v > 0).mean():>4.0%} avg {v.mean():+6.1%} med {v.median():+6.1%}")
            if parts:
                lines.append(f"  {h:>3}d n={n:>3} | " + " | ".join(parts))
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=None)
    ap.add_argument("--bench", nargs="+", default=["SPY", "QQQ", "SMH"])
    a = ap.parse_args()
    picks = pd.read_csv(PICKS)
    if a.source:
        picks = picks[picks.source.str.lower() == a.source.lower()]
    if picks.empty:
        print("No picks yet. Add rows to tracker/picks.csv")
        return
    tickers = sorted(set(picks.ticker.str.upper()) | set(a.bench))
    prices = load_prices(tickers, start="2012-01-01", refresh=True)
    s = score(picks, prices, a.bench)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    cols = [c for c in s.columns if not c.startswith("vs_") or c.endswith(("_20d", "_60d"))]
    print(s[cols].round(3).to_string(index=False))
    print("\n".join(summarize(s, a.bench)))

if __name__ == "__main__":
    main()
