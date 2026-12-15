"""Scorecard for the volatility radar: did last night's names actually land in the high-volatility tail?

Lists come from tracker/radar_lists.csv. `python vol_radar.py` saves its top names there every night
(source=radar), and the morning watchlist is saved with source=watch. This script pulls fresh daily bars
for the S&P 1500 (no cache, so during market hours today's bar is the session so far), then for each
list's next session reports, per name:
  - range_pct: true range incl. the gap, % of the prior close (what the radar predicts)
  - move_pct: close-to-close move (direction is NOT what the radar predicts; shown for context)
  - range_pctile / move_pctile: where that lands among liquid S&P 1500 stocks that day (100 = biggest)
and per list: lift (picks' mean range / the average stock's), and the top-10% hit rate (random = 10%).
SPY and QQQ are shown for scale. Results are upserted into tracker/radar_scores.csv; an intraday run is
marked partial=y and gets replaced by the after-close run.

Backtest bar (HAR + earnings): lift ~2.1x (point-in-time S&P 500) to ~2.6x (S&P 1500), 64-78% in the top 10%.
One day is one sample. Judge after 10-20 sessions.

Usage:  python radar_score.py                 # score every list whose next session has started
        python radar_score.py --date 2026-12-11 --source watch
"""
from __future__ import annotations

import argparse
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from bread.radar_log import (LISTS, SCORES, append_scores, calibration_summary, day_measures, score_list, summarize,
                             window_range)
from bread.universe import sp1500

ET = ZoneInfo("America/New_York")
IV_LOG = LISTS.with_name("iv_log.csv")


def load_lists(top: int) -> pd.DataFrame:
    frames = []
    if LISTS.exists():
        frames.append(pd.read_csv(LISTS, dtype={"list_date": str}))
    if IV_LOG.exists():                       # nights logged before radar_lists.csv existed
        iv = pd.read_csv(IV_LOG, dtype={"date": str}).rename(columns={"date": "list_date", "radar_rank": "rank"})
        iv["source"] = "radar"
        frames.append(iv)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True).drop_duplicates(["list_date", "source", "ticker"])
    radar = df["source"] == "radar"
    return pd.concat([df[~radar], df[radar & (df["rank"] <= top)]], ignore_index=True)


def fetch(tickers: list[str]) -> dict[str, pd.DataFrame]:
    import yfinance as yf

    from in_play import batched
    bars = batched(yf, sorted(set(tickers)), period="3mo", interval="1d")
    fields = ("Open", "High", "Low", "Close", "Volume")
    return {k: pd.DataFrame({t: d[k] for t, d in bars.items()}).sort_index() for k in fields}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=25, help="radar names per night to score")
    ap.add_argument("--date", help="only the list made on this date (YYYY-MM-DD)")
    ap.add_argument("--source", help="only this source (radar, watch)")
    a = ap.parse_args()

    lists = load_lists(a.top)
    if lists.empty:
        print("No lists yet. Each evening run:  python vol_radar.py   (it saves tracker/radar_lists.csv)")
        return
    if a.date:
        lists = lists[lists["list_date"] == a.date]
    if a.source:
        lists = lists[lists["source"] == a.source]

    f = fetch(sp1500() + ["SPY", "QQQ"] + lists["ticker"].tolist())
    f = {k: v.set_axis(pd.to_datetime(v.index).tz_localize(None).normalize()) for k, v in f.items()}
    range_pct, move_pct, eligible = day_measures(f)
    eligible[[c for c in ("SPY", "QQQ") if c in eligible]] = False    # ETFs are shown for scale, not ranked
    now = datetime.now(ET)
    today = pd.Timestamp(now.date())

    all_scored = []
    pd.set_option("display.width", 200)
    first_ok = range_pct.index[min(25, len(range_pct.index) - 1)]       # eligibility needs ~20 days of history
    complete_through = range_pct.index[-1] if (now.hour, now.minute) >= (16, 15) or range_pct.index[-1] < today \
        else range_pct.index[range_pct.index < today][-1]
    done = set()
    if SCORES.exists():                       # lists whose 10-day window is already scored are final: skip them
        old = pd.read_csv(SCORES, dtype={"list_date": str})
        if "range_10d" in old:
            fin = old[old["range_10d"].notna() & (old["partial"].fillna("") != "y")]
            done = set(zip(fin["list_date"], fin["source"]))
    for (ld, src), picks in lists.groupby(["list_date", "source"], sort=True):
        if (ld, src) in done:
            continue
        if pd.Timestamp(ld) < first_ok:
            print(f"[score] {src} list from {ld} is older than the downloaded history; left as previously scored")
            continue
        after = range_pct.index[range_pct.index > pd.Timestamp(ld)]
        if not len(after):
            continue
        session = after[0]
        partial = session == today and (now.hour, now.minute) < (16, 15)
        windows = {h: window_range(f, pd.Timestamp(ld), h, complete_through) for h in (5, 10)}
        sc = score_list(picks.sort_values("rank"), session, range_pct, move_pct, eligible, windows)
        sc["partial"] = "y" if partial else ""
        sc["scored_at"] = now.strftime("%Y-%m-%d %H:%M ET")
        all_scored.append(sc)
        s = summarize(sc, range_pct, eligible)
        if not s:
            continue
        tag = f" (PARTIAL: as of {now:%H:%M} ET, session still open)" if partial else ""
        print(f"\n== {src} list from {ld}, scored on {session.date()}{tag} ==")
        show = sc[["rank", "ticker", "group", "exp_1d", "mean_1d", "p90_1d", "range_pct", "move_pct", "range_pctile",
                   "move_pctile", "range_5d", "range_10d"]]
        pct = lambda x: "" if pd.isna(x) else f"{x:.1%}"
        print(show.to_string(index=False, na_rep="", formatters={
            "exp_1d": pct, "mean_1d": pct, "p90_1d": pct, "range_pct": pct, "move_pct": "{:+.1%}".format,
            "range_pctile": "{:.0f}".format, "move_pctile": "{:.0f}".format, "range_5d": pct, "range_10d": pct}))
        for etf in ("SPY", "QQQ"):
            if etf in range_pct:
                print(f"  {etf}: range {range_pct.at[session, etf]:.1%}, move {move_pct.at[session, etf]:+.1%}")
        print(f"  Universe ({sc['universe_n'].iat[0]} liquid S&P 1500 names): mean range {s['universe_mean']:.1%},"
              f" median {s['universe_median']:.1%}")
        print(f"  Picks: mean range {s['pick_range']:.1%} -> lift {s['lift']:.2f}x"
              f" ({s['lift_by_group']:.2f}x counting each group once);"
              f" {s['top10_rate']:.0%} in the day's top 10% (random 10%); median percentile {s['median_pctile']:.0f}")

    if all_scored:
        hist = append_scores(pd.concat(all_scored, ignore_index=True))
    elif SCORES.exists():
        print("No new sessions to score.")
        hist = pd.read_csv(SCORES, dtype={"list_date": str})
    else:
        print("Nothing to score yet: no list's next session has started.")
        return
    final = hist[hist["partial"].fillna("") != "y"]
    for src, g in final.groupby("source"):
        days = g.groupby("list_date")
        print(f"\nAll completed {src} sessions ({days.ngroups}): top-10% hit rate {g['top10_range'].astype(float).mean():.0%},"
              f" median percentile {g['range_pctile'].median():.0f}. Judge after 10-20 sessions.")
    cal = calibration_summary(final)
    if len(cal):
        print("\nCalibration, all completed names (is the forecast honest?). realized/mean should hover near 1.00 and"
              " inside_80% near 80%;\nrealized/point uses the median-type number the list showed before Dec 15 (expect ~1.1)."
              " Needs a few hundred names before it means anything:")
        print(cal.to_string(formatters={"names": "{:.0f}".format, "lists": "{:.0f}".format,
                                        "names_with_band": "{:.0f}".format, "realized/point": "{:.2f}".format,
                                        "realized/mean": "{:.2f}".format, "inside_80%": "{:.0%}".format,
                                        "above_p90": "{:.0%}".format}, na_rep="-"))
    print(f"Saved to {SCORES.relative_to(SCORES.parent.parent)}")


if __name__ == "__main__":
    main()
