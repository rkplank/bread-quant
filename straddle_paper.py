"""Paper-only straddle overlay on the radar's names. DATA COLLECTION, NOT A TRADE SIGNAL.

Project rule: no options until a base strategy is proven. This script places nothing and recommends nothing.
It answers one question with forward data: when the radar flags a name, would a long ATM straddle on it have
paid, after realistic costs?

The trap: options already price expected volatility. A straddle on a name that moves 9% loses money if the
straddle cost 10%. The radar finding big movers is NOT enough; the edge would have to be that the radar
expects MORE movement than the options price in (the market underprices those names). So the key split
below is radar-vs-implied: names where the radar's forecast is high relative to the straddle price, vs low.
If those two groups earn the same, the radar knows nothing the options market doesn't, and the overlay is dead.

Data: tracker/iv_log.csv (written nightly by `python vol_radar.py --log-iv 100`): ATM strike, near expiry
(first expiry >= 4 calendar days out, usually the next weekly), straddle mid and, since Dec 15, bid/ask.

Paper trade per row, held to the near expiry (that's the only exit we can price without option history):
  entry   straddle at the logged MID (optimistic) and at the ASK (what a market order pays; rows without live
          quotes have no ask and drop out of the ask stats)
  exit    the in-the-money leg at 98% of intrinsic value at the expiry close (|S_T - K|)
  costs   Fidelity $0.65 per contract: 2 to open, 1 to close
  return  (exit - entry - commissions) / (entry + commissions), per straddle
Entries use the evening's quotes; a real fill would come the next morning at a different price. Names on the
same night are correlated (one market move hits them all), so the t-stat is computed across nights.

Usage:  python straddle_paper.py            # before the verdict date: counts and data quality only

ONE LOOK (FINDINGS 2026-12-16, pricing test pre-registration): returns are hidden until the verdict date so nobody can
stop early on a lucky stretch. The verdict itself comes from the pre-registered scorer, not from this table.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bread.iv import LOG_PATH

OUT = Path(__file__).resolve().parent / "tracker" / "straddle_paper.csv"
PER_CONTRACT = 0.65          # Fidelity options commission, per contract
EXIT_KEEP = 0.98             # sell the ITM leg at 98% of intrinsic
VERDICT_DATE = pd.Timestamp("2027-03-13")   # first weekend after the Mar 12, 2027 expiry (FINDINGS 2026-12-16)


def horizon_forecast(row: pd.Series) -> float:
    """The radar's mean range forecast for the window up to expiry (5-day or 10-day, whichever is closer)."""
    sessions = np.busday_count(pd.Timestamp(row["date"]).date(), pd.Timestamp(row["expiry_near"]).date())
    for k5, k10 in (("mean_5d", "mean_10d"), ("exp_5d", "exp_10d")):
        v = row.get(k5) if sessions <= 7 else row.get(k10)
        if pd.notna(v):
            return float(v)
    return np.nan


def settle(log: pd.DataFrame, closes: pd.DataFrame, last_complete: pd.Timestamp) -> pd.DataFrame:
    """log: iv_log rows. closes: raw (unadjusted) daily closes, dates x tickers. Returns one row per straddle."""
    rows = []
    for _, r in log.iterrows():
        t, k = r["ticker"], r.get("atm_strike")
        if pd.isna(k) or pd.isna(r.get("straddle_near_pct")) or pd.isna(r.get("expiry_near")) or t not in closes:
            continue
        d0, exp = pd.Timestamp(r["date"]), pd.Timestamp(r["expiry_near"])
        c = closes[t].dropna()
        s0 = float(c.loc[d0]) if d0 in c.index else float(r["price"])
        mid = float(r["straddle_near_pct"]) * float(r["price"])
        ask = float(r["straddle_ask_pct"]) * float(r["price"]) if pd.notna(r.get("straddle_ask_pct")) else np.nan
        comm = 3 * PER_CONTRACT / 100                   # per share of underlying
        done = exp <= last_complete
        at = c.loc[:exp] if done else c
        if at.empty or at.index[-1] <= d0:
            continue
        s_t = float(at.iloc[-1])
        payoff = abs(s_t - k) * EXIT_KEEP
        rows.append({
            "date": r["date"], "ticker": t, "radar_rank": r.get("radar_rank"), "expiry": r["expiry_near"],
            "status": "settled" if done else "open", "spot": s0, "strike": k, "spot_at_exit": s_t,
            "premium_mid_pct": mid / s0, "premium_ask_pct": ask / s0 if pd.notna(ask) else np.nan,
            "move_pct": abs(s_t - s0) / s0,
            "move/implied": abs(s_t - s0) / mid,
            "ret_mid": (payoff - mid - comm) / (mid + comm),
            "ret_ask": (payoff - ask - comm) / (ask + comm) if pd.notna(ask) else np.nan,
            "radar_forecast": horizon_forecast(r),
            "earnings_in_window": bool(r.get("reports_10d")) if pd.notna(r.get("reports_10d")) else np.nan,
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["radar/implied"] = out["radar_forecast"] / out["premium_mid_pct"]
    # Within each night: is this name's radar forecast high or low relative to its own straddle price?
    med = out.groupby("date")["radar/implied"].transform("median")
    out["radar_vs_iv"] = np.where(out["radar/implied"].isna(), "", np.where(out["radar/implied"] > med, "radar > IV", "radar <= IV"))
    return out


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    s = df[df["status"] == "settled"]
    groups = {"all logged names": s,
              "radar top 25": s[s["radar_rank"] <= 25],
              "radar ranks 26-100": s[s["radar_rank"] > 25],
              "radar > IV (top half per night)": s[s["radar_vs_iv"] == "radar > IV"],
              "radar <= IV (bottom half)": s[s["radar_vs_iv"] == "radar <= IV"],
              "earnings within 10 days": s[s["earnings_in_window"] == True],      # noqa: E712
              "no earnings within 10 days": s[s["earnings_in_window"] == False]}  # noqa: E712
    rows = {}
    for name, g in groups.items():
        if g.empty:
            continue
        nights = g.groupby("date")["ret_mid"].mean()
        t = nights.mean() / (nights.std(ddof=1) / np.sqrt(len(nights))) if len(nights) > 2 and nights.std() > 0 else np.nan
        rows[name] = {"straddles": len(g), "nights": len(nights),
                      "avg move/implied": g["move/implied"].mean(),
                      "avg ret (mid fill)": g["ret_mid"].mean(), "median ret (mid)": g["ret_mid"].median(),
                      "avg ret (ask fill)": g["ret_ask"].mean(), "win rate (ask)": (g["ret_ask"].dropna() > 0).mean(),
                      "t across nights (mid)": t}
    return pd.DataFrame(rows).T


def fetch_closes(tickers: list[str], start: pd.Timestamp) -> pd.DataFrame:
    import yfinance as yf

    from in_play import batched
    bars = batched(yf, sorted(set(tickers)), start=str((start - pd.Timedelta(days=5)).date()), interval="1d")
    c = pd.DataFrame({t: d["Close"] for t, d in bars.items()}).sort_index()
    return c.set_axis(pd.to_datetime(c.index).tz_localize(None).normalize())


def main() -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    if not LOG_PATH.exists():
        print("No tracker/iv_log.csv yet. Run nightly:  python vol_radar.py --log-iv 100")
        return
    log = pd.read_csv(LOG_PATH, dtype={"date": str})
    closes = fetch_closes(log["ticker"].unique().tolist(), pd.Timestamp(log["date"].min()))
    from datetime import datetime
    from zoneinfo import ZoneInfo
    now = datetime.now(ZoneInfo("America/New_York"))
    last = closes.index[-1]
    if last == pd.Timestamp(now.date()) and (now.hour, now.minute) < (16, 15):
        last = closes.index[-2]
    df = settle(log, closes, last)
    if df.empty:
        print("Nothing to settle yet.")
        return
    n_open = int((df["status"] == "open").sum())
    if pd.Timestamp(now.date()) < VERDICT_DATE:
        settled = df[df["status"] == "settled"]
        print("PAPER ONLY. Returns are hidden until the pre-registered verdict date "
              f"({VERDICT_DATE.date()}); see FINDINGS 2026-12-16.\n")
        print(f"straddles logged and priceable: {len(df)}  settled: {len(settled)}  open: {n_open}")
        print(f"expiry weeks settled: {settled['expiry'].nunique()}  "
              f"with live ask: {int(settled['premium_ask_pct'].notna().sum())}")
        return
    df.to_csv(OUT, index=False, float_format="%.5g")
    print("PAPER ONLY. Data collection, not a trade signal. Project rule: no options until a base strategy is proven.\n")
    summ = summarize(df)
    if summ.empty:
        print(f"No straddle has reached expiry yet ({n_open} open). Check back after the first weekly expiry.")
        return
    pct = "{:+.1%}".format
    print(summ.to_string(formatters={"straddles": "{:.0f}".format, "nights": "{:.0f}".format,
                                     "avg move/implied": "{:.2f}".format, "avg ret (mid fill)": pct,
                                     "median ret (mid)": pct, "avg ret (ask fill)": pct,
                                     "win rate (ask)": "{:.0%}".format, "t across nights (mid)": "{:.1f}".format},
                         na_rep="-"))
    print(f"\n{n_open} straddles still open. Saved to tracker/{OUT.name}.")
    print("\nHow to read it:\n"
          "- move/implied: the stock's move to expiry divided by the straddle price. Below 1.00 = options overpriced the move.\n"
          "- The test that matters is 'radar > IV' vs 'radar <= IV'. If they earn about the same, the radar is finding\n"
          "  big movers the options market already prices, and there is no overlay edge. Say so and stop.\n"
          "- Long straddles lose on most expiries and win big occasionally; averages swing on a few names. Don't read\n"
          "  anything into fewer than ~20 nights / 300 straddles, and judge on the ask-fill column, not the mid.\n"
          "- Earnings straddles usually lose: implied vol is bid up before the report and collapses after it.")


if __name__ == "__main__":
    main()
