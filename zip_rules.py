"""Test ZipTrader's (Charlie's) recurring chart claims on a broad universe instead of one ticker.

In his videos each rule is shown on the one stock he is pitching ("TSM's death cross was higher
16 of 19 times a year later"). That is a sample picked after the fact. This script runs the same
rules on the whole S&P 1500 (+ QQQ/SPY) and asks: after the signal, did the stock beat SPY by more
than a random day for the same stocks would have?

Signals (all decided at the close, entry at the next day's open, like score_picks.py):

  death_cross     50-day SMA crosses below the 200-day SMA                 (TSM, Dec 13 video)
  golden_cross    50-day SMA crosses above the 200-day SMA                 (cyber, Dec 8 video)
  lose_200_after_run  first close below the 200-day after being >=30% above it in the past 6 months (AMD)
  drawdown_40     first close >=40% below the running record close          (MU; "down 50%+" for TER/SYM)
  week_up_20      first day the 5-day gain reaches +20%                     (PANW)
  stretch_50      first close >=50% above a rising 200-day SMA               (cyber "stretch test")
  vol_rebound     +7% day on >=2x 50-day volume while >=20% off the record  ("always follow the volume", TSM/MU Nov 23)
  ath_breakout_3x new record close on >=3x 50-day volume after a >=15% drawdown in the prior 60 days (PANW Dec 3)
  reversal_day    gaps down >=3%, trades >=5% under prior close, closes in the top 30% of the day's range
                  on >=1.4x 20-day volume                                   (SPCX Nov 25)
  down_weeks_5    5 straight down weeks (NVDA, Nov 17)
  below_200_23    first close >=23% under the 200-day (NVDA, Nov 17)
  rsi_15          RSI(14) at or below 15 (NVDA, Nov 23)
  swing_reclaim   "breathing or breaking": >=30% off the record, below the 50-day, first close above the
                  prior 10-day high (his key-level reclaims, Nov 11-25). _up200 also needs a rising 200-day
  capitulation_bar  -5% day on >=1.75x volume while >=30% off the record (he says wait; negative = he's right)
  vix_35          VIX first closes >=35 after 3 months below it -> buy QQQ (Nov 23)
  ndx_down_15     QQQ first closes >=15% below its record                   (Nasdaq 100 dip-buy, Dec 13 video)
                  (edge here = QQQ's raw return after the signal minus QQQ's return after any day)

Each signal keeps at most one event per ticker per `--cooldown` trading days. Forward windows are
10 days (our swing horizon), 20, 60 and 252 (his one-year horizon).

Columns:
  n / months      events and distinct calendar months they fall in (clustering check)
  ret_h           mean forward return
  hit_h           share of events up after h days
  edge_h          mean (stock - SPY) after the signal MINUS the same for every eligible day.
                  This is the number that matters. Survivorship bias lifts the baseline too,
                  so subtracting it removes most of that bias.
  edge_bydate_h   same, but each signal date counts once (so one crash day with 300 events
                  doesn't dominate)
  edge_vm_h       edge vs random days of stocks in the SAME volatility decile (60-day vol). Our universe
                  is today's S&P 1500, so volatile stocks that later died are missing; survivors among
                  volatile stocks look great. Signals that fire on volatile stocks inherit that. This
                  column removes most of it.
  mae20           mean worst low within 20 days vs entry (how much pain to sit through)

A rule is only worth building on if edge is positive in BOTH periods (pre-2020 and 2020+),
for the bydate version too.

Usage:
    python zip_rules.py                       # S&P 1500, 2012+
    python zip_rules.py --cooldown 60 --split 2020-01-01
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bread.indicators import rsi

HORIZONS = [10, 20, 60, 252]
# index signals: name -> (column the signal is computed on, column that is traded)
INDEX_ONLY = {"ndx_down_15": ("QQQ", "QQQ"), "vix_35": ("^VIX", "QQQ")}


def panels(prices: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    return {k: pd.DataFrame({t: d[k] for t, d in prices.items()}).sort_index()
            for k in ("Open", "High", "Low", "Close", "Volume")}


def first(cond: pd.DataFrame) -> pd.DataFrame:
    """True only on the day a condition turns on."""
    prev = cond.shift(1, fill_value=False).astype(bool)
    return cond & ~prev


def weekly_streak(c: pd.DataFrame, n: int) -> pd.DataFrame:
    """True on the last trading day of the week that completes n straight down weeks (first time only)."""
    week = c.index.to_period("W-FRI")
    last_day = pd.Series(c.index, index=c.index).groupby(week).max()
    wk = c.groupby(week).last()
    down = (wk.pct_change() < 0).astype(int)
    cs = down.cumsum()
    streak = cs - cs.where(down == 0).ffill().fillna(0)
    hit = (streak == n)
    hit.index = last_day.loc[hit.index].to_numpy()
    out = pd.DataFrame(False, index=c.index, columns=c.columns)
    out.loc[hit.index] = hit.to_numpy()
    return out


def signals(p: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    o, h, l, c, v = (p[k] for k in ("Open", "High", "Low", "Close", "Volume"))
    sma50 = c.rolling(50, min_periods=50).mean()
    sma200 = c.rolling(200, min_periods=200).mean()
    v50 = v.rolling(50, min_periods=50).mean().shift(1)
    v20 = v.rolling(20, min_periods=20).mean().shift(1)
    record = c.cummax()
    enough = c.notna().cumsum() >= 252                  # need a year of history for "record"
    dd = (c / record).where(enough)
    pc = c.shift(1)
    rng = (h - l).replace(0, np.nan)

    above = sma50 > sma200
    s = {
        "death_cross": first(~above & sma200.notna()) & above.shift(1, fill_value=False),
        "golden_cross": first(above) & sma200.shift(1).notna(),
        "lose_200_after_run": first(c < sma200) & ((c / sma200).rolling(126).max().shift(1) >= 1.30),
        "drawdown_40": first(dd <= 0.60),
        "week_up_20": first(c / c.shift(5) - 1 >= 0.20),
        "stretch_50": first((c >= 1.5 * sma200) & (sma200 > sma200.shift(20))),
        "vol_rebound": (c / pc - 1 >= 0.07) & (v >= 2 * v50) & (dd.shift(1) <= 0.80),
        "ath_breakout_3x": (c > record.shift(1)) & enough & (v >= 3 * v50)
                           & (dd.rolling(60).min().shift(1) <= 0.85),
        "reversal_day": (o / pc - 1 <= -0.03) & (l <= 0.95 * pc) & ((c - l) / rng >= 0.70) & (v >= 1.4 * v20),
        "ndx_down_15": first(dd <= 0.85),
        # --- added from the Nov 11-25 videos ---
        "down_weeks_5": weekly_streak(c, 5),
        "below_200_23": first(c <= 0.77 * sma200),
        "rsi_15": first(c.apply(rsi) <= 15),
        # "Breathing or breaking": in a stock >=30% off its record and below its 50-day, the first close
        # above the highest close of the prior 10 days (breaks the staircase of lower highs).
        "swing_reclaim": (c > c.rolling(10).max().shift(1)) & (dd.shift(1) <= 0.70) & (pc < sma50.shift(1)),
        "swing_reclaim_up200": (c > c.rolling(10).max().shift(1)) & (dd.shift(1) <= 0.70) & (pc < sma50.shift(1))
                               & (sma200 > sma200.shift(20)),
        # Capitulation bar: he says DON'T buy it, wait for a reclaim. Negative edge here would back him.
        "capitulation_bar": (c / pc - 1 <= -0.05) & (v >= 1.75 * v50) & (dd <= 0.70),
        "vix_35": first(c >= 35) & (c.rolling(63).max().shift(1) < 35),
    }
    return {k: x.fillna(False).astype(bool) for k, x in s.items()}


def cooldown(sig: pd.DataFrame, days: int) -> pd.DataFrame:
    """Keep an event only if the same ticker had no kept event in the previous `days` rows."""
    out = pd.DataFrame(False, index=sig.index, columns=sig.columns)
    for col in sig.columns:
        idx = np.flatnonzero(sig[col].to_numpy())
        last = -10**9
        keep = []
        for i in idx:
            if i - last >= days:
                keep.append(i)
                last = i
        if keep:
            out.iloc[keep, out.columns.get_loc(col)] = True
    return out


def forward(p: dict[str, pd.DataFrame], h: int) -> pd.DataFrame:
    """Return from tomorrow's open to the close h days later."""
    return p["Close"].shift(-h) / p["Open"].shift(-1) - 1


def mae(p: dict[str, pd.DataFrame], h: int = 20) -> pd.DataFrame:
    return p["Low"].rolling(h, min_periods=1).min().shift(-h) / p["Open"].shift(-1) - 1


def _vals(df: pd.DataFrame) -> pd.Series:
    return df.stack(future_stack=True).dropna()


def study(p: dict[str, pd.DataFrame], sigs: dict[str, pd.DataFrame], eligible: pd.DataFrame,
          bench: str, split: pd.Timestamp, cool: int, vdec: pd.DataFrame | None = None) -> pd.DataFrame:
    fwd = {hz: forward(p, hz) for hz in HORIZONS}
    xs = {hz: fwd[hz].sub(fwd[hz][bench], axis=0) for hz in HORIZONS}   # stock minus SPY
    worst = mae(p)
    idx = p["Close"].index
    periods = {f"<{split.year}": idx < split, f">={split.year}": idx >= split}
    base_cache: dict = {}
    rows = []
    for name, sig in sigs.items():
        index_sig = name in INDEX_ONLY
        if index_sig:
            src, t = INDEX_ONLY[name]
            if src not in sig.columns or t not in sig.columns:
                continue
            ev_mask = pd.DataFrame(False, index=sig.index, columns=sig.columns)
            ev_mask[t] = sig[src]
            base_mask = pd.DataFrame(False, index=sig.index, columns=sig.columns)
            base_mask[t] = p["Close"][t].notna()
        else:
            ev_mask, base_mask = sig & eligible, eligible
        ev_mask = cooldown(ev_mask, cool)
        for pname, pm in periods.items():
            ev = ev_mask.loc[pm]
            n = int(ev.to_numpy().sum())
            r = {"signal": name, "period": pname, "n": n,
                 "months": int(ev.any(axis=1).groupby(ev.index.to_period("M")).any().sum()) if n else 0}
            for hz in HORIZONS:
                # Index signals: raw return vs any day in the index. Stock signals: excess over SPY.
                x = (fwd if index_sig else xs)[hz].loc[pm]
                ef, ex = _vals(fwd[hz].loc[pm][ev]), _vals(x[ev])
                key = (index_sig, pname, hz)
                if key not in base_cache or index_sig:
                    bx = _vals(x[base_mask.loc[pm]])
                    base_cache[key] = (bx.mean(), bx.groupby(level=0).mean().mean())
                base, base_bd = base_cache[key]
                r[f"ret_{hz}"] = ef.mean()
                r[f"hit_{hz}"] = (ef > 0).mean() if len(ef) else np.nan
                r[f"edge_{hz}"] = ex.mean() - base
                r[f"edge_bydate_{hz}"] = ex.groupby(level=0).mean().mean() - base_bd
                if vdec is not None and not index_sig:
                    # Volatility-matched: compare each event with random days of stocks in the same
                    # volatility decile. Survivorship bias is biggest in volatile stocks, so this is fairer.
                    vkey = ("vm", pname, hz)
                    if vkey not in base_cache:
                        d_all = _vals(vdec.loc[pm][base_mask.loc[pm]])
                        bxa = _vals(x[base_mask.loc[pm]])
                        j = pd.concat([bxa.rename("x"), d_all.rename("d")], axis=1, join="inner")
                        base_cache[vkey] = j.groupby("d")["x"].mean()
                    j = pd.concat([ex.rename("x"), _vals(vdec.loc[pm][ev]).rename("d")], axis=1, join="inner")
                    r[f"edge_vm_{hz}"] = (j["x"] - j["d"].map(base_cache[vkey])).mean() if len(j) else np.nan
            r["mae20"] = _vals(worst.loc[pm][ev]).mean()
            rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    from bread.data import load_prices
    from bread.universe import sp1500

    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2012-01-01")
    ap.add_argument("--split", default="2020-01-01")
    ap.add_argument("--cooldown", type=int, default=20)
    ap.add_argument("--min-dollar-vol", type=float, default=20e6)
    ap.add_argument("--min-price", type=float, default=5.0)
    ap.add_argument("--tickers", nargs="*", help="override the S&P 1500 universe")
    a = ap.parse_args()

    tickers = sorted(set((a.tickers or sp1500()) + ["SPY", "QQQ", "^VIX"]))
    prices = load_prices(tickers, start=a.start)
    p = panels(prices)
    c, v = p["Close"], p["Volume"]
    eligible = ((c * v).rolling(20).mean() >= a.min_dollar_vol) & (c >= a.min_price)
    eligible[[t for t in ("SPY", "QQQ", "^VIX") if t in eligible.columns]] = False                      # stock signals only on stocks
    vol60 = c.pct_change().rolling(60).std().where(eligible)
    vdec = np.floor(vol60.rank(axis=1, pct=True).clip(upper=0.9999) * 10)
    res = study(p, signals(p), eligible, "SPY", pd.Timestamp(a.split), a.cooldown, vdec)

    out = Path("results")
    out.mkdir(exist_ok=True)
    res.to_csv(out / "zip_rules.csv", index=False)
    pd.set_option("display.width", 200, "display.max_columns", 30)
    show = ["signal", "period", "n", "months"] + [f"edge_{h}" for h in HORIZONS] + \
           [f"edge_bydate_{h}" for h in (10, 252)] + [f"edge_vm_{h}" for h in (10, 252)] + ["hit_252", "mae20"]
    fmt = res[show].copy()
    for col in show[4:]:
        fmt[col] = (fmt[col] * 100).round(1)
    print("Edge = signal's excess return vs SPY minus a random eligible day's, in % (positive = signal helps)")
    print(fmt.to_string(index=False))
    print(f"\nFull table: {out / 'zip_rules.csv'}")


if __name__ == "__main__":
    main()
