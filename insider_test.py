"""Pre-registered test: small-cap cluster insider buying (spec: FINDINGS.md, 2026-12-15 night).

Signal: 2+ distinct officers/directors (no 10% owners) buy in the open market (code P) within 30 calendar days,
combined >= $100k. Enter at the next open after the Form 4 FILING date, hold 63 sessions (21 and 126 reported).
Universe at the signal: market cap $50M-$2B, close > $2, 20-day average dollar volume > $250k.
Costs 0.5% each way under $300M cap, 0.25% otherwise. Abnormal return = stock minus IWM over the same window.

Tune on signals filed 2006-2017 (every run is logged as a variant). The 2018+ holdout runs exactly once:
    python insider_test.py                    # in-sample, spec settings (first run downloads ~3 GB from SEC)
    python insider_test.py --min-value 250000 # an in-sample variant (logged, counted)
    python insider_test.py --report-only      # reprint from cache (no price re-download, no new variant row)
    python insider_test.py --holdout          # ONE TIME: the verdict. Writes results/insider_holdout.lock

Needs SEC_USER_AGENT (same as the radar). Yahoo lacks most delisted names: signals with no price data count IN the
pass statistics (spec clarification), dated from SEC filings: -30% if the company stopped filing inside the hold,
missing data (booked like IWM minus costs; -30% and testable-mean bounds printed) if it kept filing. A priced name
whose prices stop mid-hold is booked at -30% (spec).
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

SPLIT = pd.Timestamp("2018-01-01")
START = pd.Timestamp("2006-01-01")
HOLDS = (21, 63, 126)
PRIMARY = 63
DELIST_RET = -0.30
MISSING = ("alive", "unknown")       # untestable statuses that are missing data, not a death during the hold
VERDICT_MISSING = "zero"             # pre-registered booking of missing data (FINDINGS 2026-12-15, filing-history dating)
MISSING_RULES = {"zero": "like IWM minus costs (verdict)", "delist30": "all at -30% (old flat rule)",
                 "testable": "at the testable names' mean"}
BOOKING = "filing-dated"             # how untestable signals are booked (variants log column; old rows: flat-30)
RESULTS = Path(__file__).resolve().parent / "results"
LOCK = RESULTS / "insider_holdout.lock"
VARIANTS = RESULTS / "insider_variants.csv"


# ---------------------------------------------------------------- signals

def find_signals(buys: pd.DataFrame, window: int = 30, min_insiders: int = 2, min_value: float = 100_000,
                 cooldown: int = 90) -> pd.DataFrame:
    """One row per event: issuer_cik, symbol, signal (filing date that completes the cluster), n_insiders, value.
    Uses only filings known on each filing date. Value counts each transaction once (joint filers share it)."""
    out = []
    b = buys.sort_values(["issuer_cik", "filed", "trade_date"])
    for cik, g in b.groupby("issuer_cik", sort=False):
        last_sig = None
        tx = g.drop_duplicates(["accession", "trans_sk"])
        for f, today in g.groupby("filed", sort=True):
            if last_sig is not None and (f - last_sig).days < cooldown:
                continue
            end = today["trade_date"].max()
            lo = end - pd.Timedelta(days=window - 1)
            known = g[(g["filed"] <= f) & (g["trade_date"] >= lo) & (g["trade_date"] <= end)]
            owners = known["owner_cik"].nunique()
            if owners < min_insiders:
                continue
            kt = tx[(tx["filed"] <= f) & (tx["trade_date"] >= lo) & (tx["trade_date"] <= end)]
            value = float(kt["value"].sum())
            if value < min_value:
                continue
            out.append((cik, today["symbol"].iloc[-1], f, owners, value))
            last_sig = f
    return pd.DataFrame(out, columns=["issuer_cik", "symbol", "signal", "n_insiders", "value"])


# ---------------------------------------------------------------- trade outcomes

def cost_for(cap: float) -> float:
    return 0.005 if cap < 300e6 else 0.0025


def outcome(px: pd.DataFrame, bench: pd.DataFrame, signal: pd.Timestamp, hold: int, cost: float,
            data_end: pd.Timestamp) -> dict | None:
    """Entry at the first session after `signal`, exit at the close of session `hold` (entry day counted).
    Returns None if the hold hasn't finished yet. 'gone' = prices stop before the exit while the market went on."""
    i0 = int(px.index.searchsorted(signal, side="right"))
    if i0 >= len(px) and px.index[-1] >= data_end - pd.Timedelta(days=7):
        return None                                                   # no session after the signal yet
    j0 = int(bench.index.searchsorted(signal, side="right")) if i0 >= len(px) else int(bench.index.searchsorted(px.index[i0]))
    entry_day = bench.index[j0] if j0 < len(bench) else None
    if entry_day is None:
        return None
    jx = j0 + hold - 1
    if jx >= len(bench):
        return None                                                   # window not finished in the data
    exit_day = bench.index[jx]
    b_ret = float(bench["Close"].iloc[jx] / bench["Open"].iloc[j0] - 1)
    ix = i0 + hold - 1
    if i0 >= len(px):
        r, gone = DELIST_RET, True                                    # stopped trading before the entry
    elif ix < len(px) and px.index[ix] == exit_day:
        r, gone = float(px["Close"].iloc[ix] / float(px["Open"].iloc[i0]) - 1), False
    elif px.index[-1] < exit_day - pd.Timedelta(days=7):
        r, gone = DELIST_RET, True                                    # stopped trading mid-hold: spec says -30%
    else:                                                             # calendar mismatch: use the last close <= exit
        k = int(px.index.searchsorted(exit_day, side="right")) - 1
        r, gone = float(px["Close"].iloc[k] / float(px["Open"].iloc[i0]) - 1), False
    net = r - 2 * cost
    return {"gone": gone, "entry": entry_day, "exit": exit_day, "ret": net, "bench": b_ret, "abn": net - b_ret}


def untestable_row(sig_row, bench: pd.DataFrame, status_fn=None) -> dict:
    """A signal we can't price (no ticker / no Yahoo data, mostly delisted since) counts IN the pass statistics,
    measured against IWM over the window it would have had. Booked here at -30% minus small-cap costs; with
    status_fn(cik, entry, exit) -> (status, merger) each hold is dated from SEC filings, and book_missing()
    re-books the ones that were still alive (or can't be dated) as missing data. status_fn=None: all 'gone'."""
    cost = 0.005
    row = {"ticker": None, "symbol": getattr(sig_row, "symbol", None), "issuer_cik": int(sig_row.issuer_cik),
           "signal": sig_row.signal, "cap": np.nan,
           "cost": cost, "n_insiders": sig_row.n_insiders, "value": sig_row.value, "untestable": True}
    j0 = int(bench.index.searchsorted(sig_row.signal, side="right"))
    for h in HOLDS:
        jx = j0 + h - 1
        if jx >= len(bench):
            row.update({f"abn_{h}": np.nan, f"ret_{h}": np.nan, f"gone_{h}": False})
            if h == PRIMARY:
                row["entry"] = row["exit"] = pd.NaT
            continue
        r = DELIST_RET - 2 * cost
        b = float(bench["Close"].iloc[jx] / bench["Open"].iloc[j0] - 1)
        status, merger = status_fn(int(sig_row.issuer_cik), bench.index[j0], bench.index[jx]) if status_fn \
            else ("gone", False)
        row.update({f"abn_{h}": r - b, f"ret_{h}": r, f"gone_{h}": status == "gone", f"bench_{h}": b,
                    f"status_{h}": status, f"merger_{h}": merger})
        if h == PRIMARY:
            row["entry"], row["exit"] = bench.index[j0], bench.index[jx]
    return row


def screen(px: pd.DataFrame, signal: pd.Timestamp) -> tuple[float, float] | None:
    """Close and 20-day average dollar volume on the last session on or before the signal date."""
    k = int(px.index.searchsorted(signal, side="right")) - 1
    if k < 19:
        return None
    c = float(px["Close"].iloc[k])
    dv = float((px["Close"].iloc[k - 19:k + 1] * px["Volume"].iloc[k - 19:k + 1]).mean())
    return c, dv


def build_events(sig: pd.DataFrame, prices: dict, tickers: dict, shares_fn, bench: pd.DataFrame,
                 min_cap=50e6, max_cap=2e9, min_price=2.0, min_dollar_vol=250e3,
                 status_fn=None) -> tuple[pd.DataFrame, dict]:
    """Apply the universe screen and compute outcomes for every hold. Returns (events, counts)."""
    data_end = bench.index[-1]
    rows, counts = [], {"signals": len(sig), "no_ticker": 0, "no_prices": 0, "screen_price_liq": 0,
                        "no_shares": 0, "screen_cap": 0}
    untestable = []
    for s in sig.itertuples(index=False):
        t = tickers.get(int(s.issuer_cik))
        if t is None:
            counts["no_ticker"] += 1
            untestable.append(s.signal)
            rows.append(untestable_row(s, bench, status_fn))
            continue
        px = prices.get(t)
        if px is None or px.empty or px.index[0] > s.signal or px.index[-1] < s.signal - pd.Timedelta(days=7):
            counts["no_prices"] += 1
            untestable.append(s.signal)
            rows.append(untestable_row(s, bench, status_fn))
            continue
        sc = screen(px, s.signal)
        if sc is None or sc[0] <= min_price or sc[1] <= min_dollar_vol:
            counts["screen_price_liq"] += 1
            continue
        sh = shares_fn(int(s.issuer_cik), s.signal)
        if not np.isfinite(sh):
            counts["no_shares"] += 1
            continue
        cap = sh * sc[0]
        if not (min_cap <= cap <= max_cap):
            counts["screen_cap"] += 1
            continue
        cost = cost_for(cap)
        row = {"ticker": t, "issuer_cik": int(s.issuer_cik), "signal": s.signal, "cap": cap, "cost": cost,
               "n_insiders": s.n_insiders, "value": s.value, "untestable": False,
               **{f"status_{h}": "priced" for h in HOLDS}}
        for h in HOLDS:
            o = outcome(px, bench, s.signal, h, cost, data_end)
            if o is None:
                row.update({f"abn_{h}": np.nan, f"ret_{h}": np.nan, f"gone_{h}": False})
                if h == PRIMARY:
                    row["entry"] = row["exit"] = pd.NaT
                continue
            row.update({f"abn_{h}": o["abn"], f"ret_{h}": o["ret"], f"gone_{h}": o["gone"]})
            if h == PRIMARY:
                row["entry"], row["exit"] = o["entry"], o["exit"]
        rows.append(row)
    counts["_untestable"] = pd.DatetimeIndex(untestable)
    return pd.DataFrame(rows), counts


# ---------------------------------------------------------------- statistics

def stats(ev: pd.DataFrame, hold: int) -> dict:
    col = f"abn_{hold}"
    e = ev.dropna(subset=[col])
    if e.empty:
        return {"n": 0}
    month = e["signal"].dt.to_period("M")
    m = e.groupby(month)[col].mean()
    t_month = float(m.mean() / (m.std(ddof=1) / np.sqrt(len(m)))) if len(m) > 2 and m.std(ddof=1) > 0 else np.nan
    yr = e.groupby(e["signal"].dt.year)[col].agg(["mean", "size"])
    yr = yr[yr["size"] >= 10]
    return {"n": len(e), "mean_abn": float(e[col].mean()), "median_abn": float(e[col].median()),
            "hit": float((e[col] > 0).mean()), "t_month": t_month, "months": len(m),
            "pos_years": float((yr["mean"] > 0).mean()) if len(yr) else np.nan, "years": len(yr),
            "gone": int(e[f"gone_{hold}"].sum()), "mean_raw": float(e[f"ret_{hold}"].mean())}


def portfolio(ev: pd.DataFrame, prices: dict, qqq: pd.DataFrame, start, end, slots: int = 10) -> dict:
    """Equal-weight, at most `slots` positions: each new event gets 1/slots of current equity if a slot is free."""
    e = ev.dropna(subset=["entry", "exit"]).sort_values("entry")
    e = e[(e["signal"] >= start) & (e["signal"] < end)]
    days = qqq.index[(qqq.index >= start) & (qqq.index < end + pd.Timedelta(days=200))]
    cash, open_pos, curve, taken, skipped = 1.0, [], [], 0, 0
    by_day = {d: g for d, g in e.groupby("entry")}
    for d in days:
        for pos in [p for p in open_pos if p["exit"] == d]:            # exits at the close (book the event's net return)
            cash += pos["alloc"] * (1 + pos["ret"])
            open_pos.remove(pos)
        if d in by_day:
            for r in by_day[d].itertuples(index=False):
                if len(open_pos) >= slots:
                    skipped += 1
                    continue
                equity = cash + sum(p["alloc"] * (1 + mark(p, prices, d)) for p in open_pos)
                alloc = min(equity / slots, cash)
                if alloc <= 0:
                    skipped += 1
                    continue
                cash -= alloc
                open_pos.append({"ticker": r.ticker, "entry": d, "exit": r.exit, "alloc": alloc,
                                 "ret": getattr(r, f"ret_{PRIMARY}"), "cost": r.cost})
                taken += 1
        curve.append((d, cash + sum(p["alloc"] * (1 + mark(p, prices, d)) for p in open_pos)))
        if d >= end and not open_pos:
            break
    if not curve:
        return {}
    c = pd.Series(dict(curve))
    q = qqq["Close"].reindex(c.index).ffill()
    q_ret = float(q.iloc[-1] / qqq["Open"].reindex(c.index).iloc[0] - 1)
    yrs = max((c.index[-1] - c.index[0]).days / 365.25, 1e-9)
    return {"total": float(c.iloc[-1] - 1), "cagr": float(c.iloc[-1] ** (1 / yrs) - 1),
            "maxdd": float((c / c.cummax() - 1).min()), "qqq_total": q_ret,
            "qqq_cagr": float((1 + q_ret) ** (1 / yrs) - 1), "taken": taken, "skipped": skipped,
            "start": c.index[0].date(), "end": c.index[-1].date()}


def mark(pos: dict, prices: dict, d) -> float:
    """Open position's return so far (net of entry cost), at the close of day d."""
    px = prices.get(pos["ticker"]) if pos["ticker"] is not None else None
    if px is None:
        return -pos["cost"]
    k = int(px.index.searchsorted(d, side="right")) - 1
    i0 = int(px.index.searchsorted(pos["entry"]))
    if k < i0 or i0 >= len(px):
        return -pos["cost"]
    return float(px["Close"].iloc[k] / px["Open"].iloc[i0] - 1) - pos["cost"]


# ---------------------------------------------------------------- missing data (filing-history dating)

def missing_mask(ev: pd.DataFrame, hold: int = PRIMARY) -> pd.Series:
    """Untestable signals that are missing data for this hold: still filing past the exit, or undatable.
    Without status columns (status_fn not used) every untestable signal counts."""
    u = ev["untestable"].astype(bool) & ev[f"abn_{hold}"].notna()
    col = f"status_{hold}"
    return u & ev[col].isin(MISSING) if col in ev else u


def book_missing(ev: pd.DataFrame, rule: str, testable_mean: dict | None = None) -> pd.DataFrame:
    """Copy of ev with missing-data signals booked by `rule` for every hold (signals that died in the hold keep
    -30%): 'delist30' leaves -30%; 'zero' = abnormal 0 before costs (IWM minus round-trip costs); 'testable' =
    abnormal return equal to `testable_mean[hold]` (the period's testable names, after costs)."""
    e = ev.copy()
    if rule == "delist30":
        return e
    for h in HOLDS:
        if f"abn_{h}" not in e:
            continue
        m = missing_mask(e, h)
        if not m.any():
            continue
        bench = e.loc[m, f"bench_{h}"] if f"bench_{h}" in e else e.loc[m, f"ret_{h}"] - e.loc[m, f"abn_{h}"]
        abn = -2 * e.loc[m, "cost"] if rule == "zero" else pd.Series((testable_mean or {}).get(h, np.nan), index=bench.index)
        e.loc[m, f"abn_{h}"] = abn
        e.loc[m, f"ret_{h}"] = bench + abn
        e.loc[m, f"gone_{h}"] = False
    return e


def status_counts(sel: pd.DataFrame, hold: int = PRIMARY) -> dict:
    e = sel[sel["untestable"].astype(bool) & sel[f"abn_{hold}"].notna()]
    col = f"status_{hold}"
    if col not in e:
        return {}
    out = e[col].value_counts().to_dict()
    out["merger_flag"] = int(e.loc[e[col] == "gone", f"merger_{hold}"].astype(bool).sum())
    return out


# ---------------------------------------------------------------- untestable disclosure (report only)

def untestable_share(ev: pd.DataFrame, hold: int = PRIMARY) -> pd.DataFrame:
    """Per signal year: completed events, how many are untestable, and the share."""
    e = ev.dropna(subset=[f"abn_{hold}"])
    if e.empty:
        return pd.DataFrame(columns=["events", "untestable", "share"])
    g = e.groupby(e["signal"].dt.year)["untestable"].agg(events="size", untestable="sum")
    g["untestable"] = g["untestable"].astype(int)
    g["share"] = g["untestable"] / g["events"]
    return g


def with_untestable_return(ev: pd.DataFrame, x: float, hold: int = PRIMARY) -> pd.DataFrame:
    """Copy of ev with every missing-data untestable signal (all untestables if undated) re-booked at raw
    return x (before costs).
    Benchmark and costs are unchanged: abn = (x - 2*cost) - (old ret - old abn)."""
    e = ev.copy()
    u = missing_mask(e, hold)
    bench = e.loc[u, f"ret_{hold}"] - e.loc[u, f"abn_{hold}"]
    net = x - 2 * e.loc[u, "cost"]
    e.loc[u, f"ret_{hold}"] = net
    e.loc[u, f"abn_{hold}"] = net - bench
    return e


def breakeven(ev: pd.DataFrame, hold: int = PRIMARY, lo: float = -1.0, hi: float = 3.0,
              step: float = 0.0025) -> dict:
    """Smallest raw return (before costs) the untestable signals would all need for the 63-day pass test
    (mean abnormal > 2% AND monthly t > 2) to clear, with testable names as measured. Also the return needed
    for the mean test alone (closed form) and for t alone. NaN = not reached within [lo, hi] (or no untestables).
    Disclosure only. With filing-history dating, only the missing-data signals move; deaths in the hold stay -30%."""
    e = ev.dropna(subset=[f"abn_{hold}"])
    u = missing_mask(e, hold)
    out = {"n": len(e), "n_untestable": int(u.sum()), "mean_only": np.nan, "t_only": np.nan, "both": np.nan}
    if not u.any():
        return out
    tst_sum = float(e.loc[~u, f"abn_{hold}"].sum())
    bench = e.loc[u, f"ret_{hold}"] - e.loc[u, f"abn_{hold}"]
    # mean > 2%:  (tst_sum + sum(x - 2c - b)) / n > 0.02
    out["mean_only"] = float((0.02 * len(e) - tst_sum + (2 * e.loc[u, "cost"] + bench).sum()) / u.sum())
    for x in np.arange(lo, hi + step / 2, step):
        st = stats(with_untestable_return(e, float(x), hold), hold)
        t_ok = (st.get("t_month") or 0) > 2
        if t_ok and np.isnan(out["t_only"]):
            out["t_only"] = float(x)
        if t_ok and st["mean_abn"] > 0.02:
            out["both"] = float(x)
            break
    return out


def print_untestable(sel: pd.DataFrame) -> dict:
    """Untestable share by year, then the breakeven line. Report-only (added before results were seen)."""
    tab = untestable_share(sel)
    if tab.empty:
        return {}
    tot_u, tot_n = int(tab["untestable"].sum()), int(tab["events"].sum())
    print(f"Untestable signals (no ticker / no Yahoo prices): {tot_u:,} of {tot_n:,} completed "
          f"63-day events = {tot_u / tot_n:.0%}")
    sc = status_counts(sel)
    if sc:
        print(f"  SEC filing dating (63-day hold): {sc.get('gone', 0):,} stopped filing inside the hold -> -30% "
              f"({sc.get('merger_flag', 0):,} of them with merger documents, so -30% is harsh for those); "
              f"{sc.get('alive', 0):,} kept filing past the exit and {sc.get('unknown', 0):,} can't be dated -> "
              "missing data, booked per the bounds below")
    print("  by year: " + ", ".join(f"{r.Index} {r.share:.0%} ({int(r.untestable)}/{int(r.events)})" for r in tab.itertuples()))
    be = breakeven(sel)
    f = lambda v: "not reached up to +300%" if np.isnan(v) else f"{v:+.1%}"
    print(f"BREAKEVEN (disclosure only): the {be['n_untestable']:,} untestable signals that are missing data would "
          f"need an average raw 63-day return of {f(be['both'])} (before 0.5% costs each way) for the pass test "
          f"(mean > 2% AND t > 2) to clear. Mean test alone: {f(be['mean_only'])}; t test alone: {f(be['t_only'])}.")
    print("  Read it: below -30% means the test clears even if the vanished names did worse than assumed; well above "
          "what a realistic mix could return (takeovers ~+20-40%, bankruptcies ~-100%) means it fails whatever they "
          "did. In between, how the missing names are booked is what decides the verdict.")
    return be


# ---------------------------------------------------------------- report

def fmt(st: dict) -> str:
    if not st.get("n"):
        return "  no completed events"
    return (f"  events {st['n']:,} | mean abnormal vs IWM {st['mean_abn']:+.2%} (median {st['median_abn']:+.2%}, "
            f"raw mean {st['mean_raw']:+.2%}) | beat IWM {st['hit']:.0%} | t (monthly) {st['t_month']:.2f} over "
            f"{st['months']} months | positive years {st['pos_years']:.0%} of {st['years']} | booked -30% (gone) {st['gone']}")


def verdict(st: dict, pf: dict) -> list[tuple[str, bool]]:
    return [("mean 63-day abnormal > 2% after costs", st.get("mean_abn", -1) > 0.02),
            ("t (calendar-month averages) > 2", (st.get("t_month") or 0) > 2),
            ("positive in >= 60% of years", (st.get("pos_years") or 0) >= 0.60),
            ("max-10 portfolio beats QQQ after costs", pf.get("total", -1) > pf.get("qqq_total", 0))]


def report(ev: pd.DataFrame, counts: dict, prices, qqq, start, end, tag: str) -> dict:
    """Pass statistics INCLUDE untestable signals (spec clarification): those that stopped filing with the SEC
    inside the hold at -30%, missing data booked by VERDICT_MISSING; the other two bounds are printed alongside.
    Testable-only is shown too."""
    sel = ev[(ev["signal"] >= start) & (ev["signal"] < end)] if len(ev) else ev
    raw = sel
    print(f"\n=== {tag}: signals filed {start.date()} to {(end - pd.Timedelta(days=1)).date()} ===")
    res = {}
    if len(sel):
        tst = sel[~sel["untestable"].astype(bool)]
        st = stats(tst, PRIMARY)
        res["testable_only"] = st
        print(f"Testable names only ({int(sel['untestable'].sum()):,} untestable signals left OUT; flatters the result):")
        print(fmt(st))
        res["breakeven"] = print_untestable(sel)
        t_mean = {h: stats(tst, h).get("mean_abn", np.nan) for h in HOLDS}
        res["bounds"] = {}
        print("63-day pass statistics by how missing-data signals are booked (deaths in the hold always -30%):")
        for rule, label in MISSING_RULES.items():
            b = stats(book_missing(raw, rule, t_mean), PRIMARY)
            res["bounds"][rule] = b
            print(f"  {label:<32} mean abnormal {b.get('mean_abn', np.nan):+.2%} | t {b.get('t_month', np.nan):.2f}"
                  f" | positive years {b.get('pos_years', np.nan):.0%}")
        sel = book_missing(raw, VERDICT_MISSING, t_mean)
        print(f"Below: untestable signals counted IN, missing data booked {MISSING_RULES[VERDICT_MISSING]} "
              "(this is what the verdict uses).")
    for h in HOLDS:
        st = stats(sel, h) if len(sel) else {"n": 0}
        res[h] = st
        print(f"{h}-day hold{' (primary)' if h == PRIMARY else ''}:")
        print(fmt(st))
    pf = portfolio(sel, prices, qqq, start, end) if len(sel) else {}
    if pf:
        print(f"Portfolio (max 10, equal weight) {pf['start']} to {pf['end']}: total {pf['total']:+.1%} (CAGR "
              f"{pf['cagr']:+.1%}, max drawdown {pf['maxdd']:.0%}) vs QQQ {pf['qqq_total']:+.1%} (CAGR {pf['qqq_cagr']:+.1%}); "
              f"{pf['taken']} trades taken, {pf['skipped']} skipped (slots full)")
    res["pf"] = pf
    return res


def prepare(window: int = 30, min_insiders: int = 2, min_value: float = 100_000, cooldown: int = 90,
            report_only: bool = False) -> dict:
    """Load SEC purchases, find signals, price what Yahoo has, date the rest from SEC filings, build events."""
    from bread.data import load_prices
    from bread.earnings import ticker_to_cik
    from bread.insiders import classify_untestable, filing_history, load_purchases, shares_at, shares_history

    buys = load_purchases()
    buys = buys[buys["filed"] >= START]
    sig = find_signals(buys, window, min_insiders, min_value, cooldown)
    print(f"[insider] {len(buys):,} qualifying purchase rows -> {len(sig):,} cluster signals "
          f"({(sig['signal'] < SPLIT).sum():,} in 2006-17, {(sig['signal'] >= SPLIT).sum():,} in 2018+)")
    cik_to_ticker = {}
    for t, c in sorted(ticker_to_cik().items(), key=lambda kv: len(kv[0])):   # shortest symbol per CIK
        cik_to_ticker.setdefault(int(c), t)
    tickers = sorted({cik_to_ticker[int(c)] for c in sig["issuer_cik"].unique() if int(c) in cik_to_ticker})
    print(f"[insider] {len(tickers):,} still-listed companies to price (delisted ones can't be priced from Yahoo)")
    # Report-only: cached prices are used at any age (in-sample holds end in 2018) and names Yahoo refused earlier
    # are asked for again. Either way, empty answers get two retries before a name counts as untestable.
    prices = load_prices(tickers + ["IWM", "QQQ"], start="2005-06-01", any_age=report_only,
                         retry_missing=report_only)
    iwm, qqq = prices.pop("IWM"), prices.pop("QQQ")

    # Shares come from ~3,000 SEC companyfacts files on the first run (cached after): print progress so it
    # doesn't look frozen. The total is an upper bound (names failing the price/liquidity screen are never asked).
    priced = {int(c) for c in sig["issuer_cik"].unique() if cik_to_ticker.get(int(c)) in prices}
    seen: dict[int, pd.DataFrame | None] = {}

    def shares_fn(cik, when):
        if cik not in seen:
            try:
                seen[cik] = shares_history(cik)
            except Exception:
                seen[cik] = None
            if len(seen) % 250 == 0:
                print(f"[shares] {len(seen):,}/{len(priced):,} companies' share counts loaded")
        try:
            return shares_at(seen[cik], when)
        except Exception:
            return float("nan")

    # Untestable signals are dated from SEC filing history (~one submissions file per company, cached after the
    # first run): did the company stop filing inside the hold (-> -30%) or keep filing (-> missing data)?
    unpriced = {int(c) for c in sig["issuer_cik"].unique() if cik_to_ticker.get(int(c)) not in prices}
    filings: dict[int, pd.DataFrame | None] = {}

    def status_fn(cik, entry, exit_):
        if cik not in filings:
            try:
                filings[cik] = filing_history(cik)
            except Exception:
                filings[cik] = None
            if len(filings) % 250 == 0:
                print(f"[filings] {len(filings):,}/{len(unpriced):,} unpriced companies' SEC filing histories loaded")
        return classify_untestable(filings[cik], entry, exit_)

    ev, counts = build_events(sig, prices, cik_to_ticker, shares_fn, iwm, status_fn=status_fn)
    print("[insider] signal funnel: " + ", ".join(f"{k} {v:,}" for k, v in counts.items() if not k.startswith("_"))
          + f", tested {len(ev):,}")
    return {"ev": ev, "counts": counts, "prices": prices, "iwm": iwm, "qqq": qqq, "sig": sig, "buys": buys,
            "cik_to_ticker": cik_to_ticker, "filings": filings}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--min-insiders", type=int, default=2)
    ap.add_argument("--min-value", type=float, default=100_000)
    ap.add_argument("--cooldown", type=int, default=90)
    ap.add_argument("--holdout", action="store_true", help="ONE TIME: run the 2018+ holdout and print the verdict")
    ap.add_argument("--force", action="store_true", help="rerun the holdout anyway (the result is no longer clean)")
    ap.add_argument("--report-only", action="store_true",
                    help="reprint the report from cached data: no re-download of prices that are already cached "
                         "(only missing ones are retried). Same settings as an earlier run are never a new variant.")
    a = ap.parse_args()
    if not os.environ.get("SEC_USER_AGENT"):
        raise SystemExit('Set SEC_USER_AGENT first:  $env:SEC_USER_AGENT = "bread-quant YOUR-EMAIL-HERE"')
    if a.holdout and a.report_only:
        raise SystemExit("--report-only is for the in-sample report. The holdout is run once, fresh.")
    if a.holdout and LOCK.exists() and not a.force:
        raise SystemExit(f"The holdout was already run ({LOCK.read_text().strip()}). It's touched exactly once.")

    P = prepare(a.window, a.min_insiders, a.min_value, a.cooldown, a.report_only)
    ev, counts, prices, qqq = P["ev"], P["counts"], P["prices"], P["qqq"]
    unt = counts["_untestable"]
    untestable = len(unt)

    if not a.holdout:
        res = report(ev, counts, prices, qqq, START, SPLIT, "IN-SAMPLE (tuning)")
        st = res[PRIMARY]
        RESULTS.mkdir(exist_ok=True)
        row = pd.DataFrame([{"run_at": datetime.now().isoformat(timespec="seconds"), "window": a.window,
                             "min_insiders": a.min_insiders, "min_value": a.min_value, "cooldown": a.cooldown,
                             "n": st.get("n"), "mean_abn_63": st.get("mean_abn"), "t_month": st.get("t_month"),
                             "pos_years": st.get("pos_years"), "pf_total": res["pf"].get("total"),
                             "qqq_total": res["pf"].get("qqq_total"), "booking": BOOKING}])
        keys = ["window", "min_insiders", "min_value", "cooldown", "booking"]
        prior = pd.read_csv(VARIANTS) if VARIANTS.exists() else pd.DataFrame(columns=row.columns)
        if "booking" not in prior:                                  # rows from before filing-history dating
            prior["booking"] = "flat-30"
            prior.to_csv(VARIANTS, index=False)
        num = keys[:4]
        same = prior[np.isclose(prior[num].astype(float), row[num].astype(float).values).all(axis=1)
                     & (prior["booking"] == BOOKING)] if len(prior) else prior
        if len(same):
            print(f"\nSame settings as an earlier run ({same['run_at'].iloc[0]}): not logged as a new variant.")
        else:
            row.to_csv(VARIANTS, mode="a", header=not VARIANTS.exists(), index=False)
        n_var = len(pd.read_csv(VARIANTS).drop_duplicates(keys[:4]))     # signal settings; bookings are logged in FINDINGS
        print(f"\nVariants tried so far (in-sample): {n_var}. The holdout (--holdout) runs once, on the settings you pass.")
        print(f"Untestable signals (delisted / no Yahoo data): {untestable:,} of {counts['signals']:,}, counted IN the "
              "stats: -30% if SEC filings stop inside the hold, otherwise missing data booked like IWM minus costs "
              "(they skip the price/size screen).")
        return

    res = report(ev, counts, prices, qqq, SPLIT, qqq.index[-1] + pd.Timedelta(days=1), "HOLDOUT (one time)")
    st, pf = res[PRIMARY], res["pf"]
    t_only = res.get("testable_only", {})
    print(f"\nPass test both ways (63-day mean abnormal / t): untestable IN (filing-dated) "
          f"{st.get('mean_abn', float('nan')):+.2%} / {st.get('t_month', float('nan')):.2f}  |  testable only "
          f"{t_only.get('mean_abn', float('nan')):+.2%} / {t_only.get('t_month', float('nan')):.2f}. Verdict uses the first.")
    n_var = len(pd.read_csv(VARIANTS).drop_duplicates(["window", "min_insiders", "min_value", "cooldown"])) \
        if VARIANTS.exists() else 0                                 # signal settings tried; bookings aren't variants
    print(f"\nVariants tried in-sample before this holdout: {n_var}")
    print("=== Pre-registered verdict (holdout, all required) ===")
    checks = verdict(st, pf)
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'fail'}  {name}")
    passed = all(ok for _, ok in checks)
    print(f"  -> {'PASS: paper-trade it next' if passed else 'FAIL: this line of work stops (kill rule)'}")
    RESULTS.mkdir(exist_ok=True)
    LOCK.write_text(json.dumps({"run_at": datetime.now().isoformat(timespec="seconds"), "window": a.window,
                                "min_insiders": a.min_insiders, "min_value": a.min_value, "cooldown": a.cooldown,
                                "variants": n_var, "passed": passed}))


if __name__ == "__main__":
    main()
