"""Persist each night's radar list and score it against the next session's actual moves.

tracker/radar_lists.csv  one row per name per list: which names the model (or the morning watchlist)
                         flagged on list_date for the next session, with the predicted range.
tracker/radar_scores.csv one row per scored name: what that name actually did, and where it landed in
                         the day's distribution across the liquid S&P 1500.

The question is "did the picks land in the high-volatility tail?", not "did they go up".
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TRACKER = Path(__file__).resolve().parent.parent / "tracker"
LISTS = TRACKER / "radar_lists.csv"
SCORES = TRACKER / "radar_scores.csv"
LIST_COLS = ["list_date", "source", "rank", "ticker", "group", "exp_1d", "exp_5d", "exp_10d", "reports_tonight",
             "mean_1d", "p10_1d", "p90_1d", "mean_5d", "p10_5d", "p90_5d", "mean_10d", "p10_10d", "p90_10d"]
SCORE_COLS = ["list_date", "session", "source", "rank", "ticker", "group", "exp_1d", "range_pct", "move_pct",
              "range_pctile", "move_pctile", "top10_range", "top10_move", "universe_n", "partial", "scored_at",
              "mean_1d", "p10_1d", "p90_1d", "in_band_1d",
              "exp_5d", "mean_5d", "p10_5d", "p90_5d", "range_5d", "exp_10d", "mean_10d", "p10_10d", "p90_10d", "range_10d"]
FORECAST_COLS = ["mean_1d", "p10_1d", "p90_1d", "exp_5d", "mean_5d", "p10_5d", "p90_5d",
                 "exp_10d", "mean_10d", "p10_10d", "p90_10d"]


def save_list(rows: pd.DataFrame, list_date: str, source: str, path: Path = LISTS) -> pd.DataFrame:
    """rows: columns ticker (+ optional rank, group, exp_*). Re-saving the same list_date + source replaces it."""
    new = rows.copy()
    new["list_date"], new["source"] = str(list_date), source
    if "rank" not in new:
        new["rank"] = range(1, len(new) + 1)
    new = new.reindex(columns=LIST_COLS)
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        old = pd.read_csv(path, dtype={"list_date": str})
        old = old[~((old["list_date"] == str(list_date)) & (old["source"] == source))]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False, float_format="%.5g")
    return new


def day_measures(f: dict[str, pd.DataFrame], min_dollar_vol: float = 20e6, min_price: float = 5.0):
    """f: wide Open/High/Low/Close/Volume frames (dates x tickers).

    Returns range_pct (true range incl. the gap, as % of the prior close), move_pct (close-to-close)
    and an eligibility mask decided with yesterday's data only (20-day dollar volume, price).
    """
    c, h, l, v = f["Close"], f["High"], f["Low"], f["Volume"]
    pc = c.shift(1)
    tr = np.maximum(h - l, np.maximum((h - pc).abs(), (l - pc).abs()))
    dv = (c * v).rolling(20, min_periods=15).mean().shift(1)
    eligible = (dv >= min_dollar_vol) & (pc >= min_price)
    return tr / pc, c / pc - 1, eligible


def window_range(f: dict[str, pd.DataFrame], list_date: pd.Timestamp, h: int, complete_through: pd.Timestamp | None = None
                 ) -> pd.Series:
    """Realized h-session range after list_date, as the radar defines it: (max high - min low over the next h
    sessions, with list_date's close included) / list_date's close. NaN until all h sessions are complete
    (complete_through = last finished session; pass the day before today during market hours)."""
    c, hi, lo = f["Close"], f["High"], f["Low"]
    if list_date not in c.index:
        return pd.Series(np.nan, index=c.columns)
    after = c.index[c.index > list_date]
    if complete_through is not None:
        after = after[after <= complete_through]
    if len(after) < h:
        return pd.Series(np.nan, index=c.columns)
    win = after[:h]
    c0 = c.loc[list_date]
    top = np.maximum(hi.loc[win].max(), c0)
    bot = np.minimum(lo.loc[win].min(), c0)
    return (top - bot) / c0


def score_list(picks: pd.DataFrame, session: pd.Timestamp, range_pct: pd.DataFrame, move_pct: pd.DataFrame,
               eligible: pd.DataFrame, windows: dict[int, pd.Series] | None = None) -> pd.DataFrame:
    """Score one list's names on one session. Percentiles are vs the eligible universe that day
    (pick included if eligible); 100 = biggest mover. top10 = landed in the day's top 10%."""
    rng_day = range_pct.loc[session].where(eligible.loc[session]).dropna()
    mov_day = move_pct.loc[session].where(eligible.loc[session]).abs().dropna()
    out = []
    for _, r in picks.iterrows():
        t = r["ticker"]
        rg, mv = range_pct.loc[session].get(t, np.nan), move_pct.loc[session].get(t, np.nan)
        rp = 100 * (rng_day <= rg).mean() if pd.notna(rg) and len(rng_day) else np.nan
        mp = 100 * (mov_day <= abs(mv)).mean() if pd.notna(mv) and len(mov_day) else np.nan
        lo, hi = r.get("p10_1d", np.nan), r.get("p90_1d", np.nan)
        band = bool(lo <= rg <= hi) if pd.notna(rg) and pd.notna(lo) and pd.notna(hi) else np.nan
        out.append({**{k: r.get(k) for k in ("list_date", "source", "rank", "ticker", "group", "exp_1d")},
                    "session": str(session.date()), "range_pct": rg, "move_pct": mv,
                    "range_pctile": rp, "move_pctile": mp,
                    "top10_range": bool(rp >= 90) if pd.notna(rp) else np.nan,
                    "top10_move": bool(mp >= 90) if pd.notna(mp) else np.nan,
                    "universe_n": len(rng_day),
                    **{k: r.get(k, np.nan) for k in FORECAST_COLS}, "in_band_1d": band,
                    **{f"range_{h}d": (w.get(t, np.nan) if w is not None else np.nan)
                       for h, w in (windows or {5: None, 10: None}).items()}})
    return pd.DataFrame(out)


def summarize(scored: pd.DataFrame, range_pct: pd.DataFrame, eligible: pd.DataFrame,
              group_col: str = "group") -> dict:
    """Lift = picks' mean range / the eligible universe's mean range that day (same as the backtests).
    If a group column is filled, each group counts once (mean of its names), so MU-or-CIEN isn't two bets."""
    s = scored.dropna(subset=["range_pct"])
    if s.empty:
        return {}
    session = pd.Timestamp(s["session"].iat[0])
    day = range_pct.loc[session].where(eligible.loc[session]).dropna()
    by = s[group_col].fillna(s["ticker"]) if group_col in s and s[group_col].notna().any() else s["ticker"]
    g = s.groupby(by)[["range_pct", "range_pctile"]].mean()
    return {
        "names": len(s), "groups": len(g),
        "pick_range": s["range_pct"].mean(), "universe_mean": day.mean(), "universe_median": day.median(),
        "lift": s["range_pct"].mean() / day.mean(), "lift_by_group": g["range_pct"].mean() / day.mean(),
        "top10_rate": s["top10_range"].astype(float).mean(),
        "median_pctile": s["range_pctile"].median(),
    }


def append_scores(scored: pd.DataFrame, path: Path = SCORES) -> pd.DataFrame:
    """Upsert by (list_date, source, ticker): a partial intraday score is replaced by the final one."""
    new = scored.reindex(columns=SCORE_COLS)
    if path.exists():
        old = pd.read_csv(path, dtype={"list_date": str})
        key = lambda d: d["list_date"].astype(str) + "|" + d["source"].astype(str) + "|" + d["ticker"].astype(str)
        old = old[~key(old).isin(key(new))]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False, float_format="%.5g")
    return new


def calibration_summary(scores: pd.DataFrame) -> pd.DataFrame:
    """Is the radar's forecast honest? One row per horizon over every completed name in `scores`.
    realized/mean should hover around 1.00 and inside_80% around 80% once there are a few hundred names.
    realized/point uses exp_*: the median-type number shown before Dec 15 (expect ~1.1, not 1.0)."""
    rows = {}
    for h, rng, point, mean, lo, hi in [(1, "range_pct", "exp_1d", "mean_1d", "p10_1d", "p90_1d"),
                                         (5, "range_5d", "exp_5d", "mean_5d", "p10_5d", "p90_5d"),
                                         (10, "range_10d", "exp_10d", "mean_10d", "p10_10d", "p90_10d")]:
        if rng not in scores or point not in scores:
            continue
        d = scores
        y = pd.to_numeric(d[rng], errors="coerce")
        pt = pd.to_numeric(d[point], errors="coerce")
        m = pd.to_numeric(d.get(mean), errors="coerce") if mean in d else pd.Series(np.nan, index=d.index)
        l = pd.to_numeric(d.get(lo), errors="coerce") if lo in d else pd.Series(np.nan, index=d.index)
        u = pd.to_numeric(d.get(hi), errors="coerce") if hi in d else pd.Series(np.nan, index=d.index)
        ok_pt = y.notna() & pt.notna()
        ok = y.notna() & m.notna() & l.notna() & u.notna()
        if not ok_pt.any():
            continue
        rows[f"{h}-day"] = {
            "names": int(ok_pt.sum()), "lists": int(d.loc[ok_pt, "list_date"].nunique()),
            "realized/point": y[ok_pt].mean() / pt[ok_pt].mean(),
            "names_with_band": int(ok.sum()),
            "realized/mean": y[ok].mean() / m[ok].mean() if ok.any() else np.nan,
            "inside_80%": ((y[ok] >= l[ok]) & (y[ok] <= u[ok])).mean() if ok.any() else np.nan,
            "above_p90": (y[ok] > u[ok]).mean() if ok.any() else np.nan,
        }
    return pd.DataFrame(rows).T
