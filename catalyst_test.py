"""Catalyst test for the volatility radar. Pre-registered 2026-12-15: pass/fail rules are in FINDINGS.md,
written before any real-data run.

Why this test: once survivorship is removed, most of the radar's real edge is earnings (FINDINGS Dec 13,
point-in-time S&P 500: HAR + earnings 2.08x lift vs 1.89x HAR alone vs 1.85x ATR%). A LightGBM model on the
same price data lost to the plain regression, so better forecasts need better INFORMATION, not a fancier
model. Four ideas, judged exactly like vol_radar.py --test (fit 2012-19, judge 2020+), on today's S&P 1500
and on point-in-time S&P 500. Nothing here changes the live radar. A variant gets wired in only if it
passes its pre-written rule on BOTH universes, as a separate, logged change.

  H1 timing   Split the earnings flag by when the 8-K was accepted: before the open (BMO), after the close
              (AMC), or during market hours (MKT). MKT is ambiguous: often the press release came out before
              the open and the 8-K followed hours later, so the real reaction may have been the filing day
              itself, one day earlier than the radar assumes. MKT events get a second flag ("maybe it reacts
              tomorrow") on the evening before the filing day. Lyle, Rigsby, Stephan & Yohn (2018) also find
              pre-open reports carry ~28% more volatility on days 2-5, which matters for the 5/10-day windows.
  H2 history  Each stock's own past earnings reactions: reaction-day range / its normal 22-day range, average
              of the logs over up to the last 8 reports, shrunk toward the typical stock with weight n/(n+2).
              The flat flag treats a utility and a software stock the same; options desks don't.
  H3 peers    A same-GICS-sub-industry peer reports tonight, and a "bellwether" version (the reporting peer
              trades at least as much dollar volume). Hann, Kim & Zheng (2019) find peers' implied
              volatility moves with the first announcer's around its report.
  H4 regime   Market-wide range level (log median 22-day range across eligible names) as an extra input, so the
              model's long-run anchor moves with the market. Aimed at the 5/10-day under-forecast in 2020+
              (realized/mean 1.05-1.06, FINDINGS Dec 15). It's the same number for every stock on a given day,
              so it changes the LEVEL of forecasts, not the ranking.
  Holidays    Descriptive only: realized vs forecast on half days and sessions next to market holidays
              (the next three weeks have five of them).

Usage (SEC_USER_AGENT set for EDGAR; same Yahoo price cache as vol_radar.py; roughly 5-15 minutes):
    python catalyst_test.py
    python catalyst_test.py --universe pit500
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from bread.data import load_prices
from bread.earnings import OPEN_ET, edgar_earnings, to_eastern
from bread.universe import sp1500
from vol_radar import (FLAGS, HAR_FEATURES, HORIZONS, SPLIT, Z_GRID, Dist, calibration, coverage_report, evaluate,
                       forward_any, forward_range, panels, universe_for)

CLOSE_ET = pd.Timedelta(hours=16)
DEDUP = 20            # sessions: Item 2.02 filings this close to an earlier kept one are the same report (history only)
MAX_HIST = 8          # past reports used for a stock's earnings-size history
SHRINK = 2.0          # history weight n / (n + SHRINK): one past report counts 1/3, eight count 80%
HEAVY = {1: 0.015, 5: 0.08, 10: 0.12}    # earnings-heavy day: share of eligible names reporting inside the window
PEER_HEAVY = 0.05     # peer-heavy day: share of eligible names with a peer reporting tonight
MIN_NIGHT = 10        # earnings-night ranking needs at least this many eligible reporters that day
MODELS = ["M0 live (HAR + earnings + shock flags)", "M1 + timing split", "M2 + own earnings history",
          "M3 + peer reports", "M4 + market regime"]


# ---------------------------------------------------------------- earnings events with timing

def classify_events(ev: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """ev: ticker, accepted (naive US/Eastern). Adds kind and session positions (integers into `sessions`):
      kind      BMO before 9:30 on a trading day; MKT 9:30-16:00 on a trading day; AMC otherwise
                (after the close, or any time on a weekend/holiday: either way it reacts next session)
      react     reaction session, same rule as the live radar (bread.earnings.reaction_day)
      eve       the session before react: the night the radar flags
      alt_react MKT only: the filing day itself (if the press release came out before that day's open)
      alt_eve   MKT only: the session before the filing day (-1 otherwise)
    """
    ev = ev.copy()
    acc = pd.to_datetime(ev["accepted"])
    day = acc.dt.normalize()
    tod = acc - day
    s = pd.DatetimeIndex(sessions).normalize()
    on_session = day.isin(s).to_numpy()
    pre = (tod < OPEN_ET).to_numpy()
    during = (tod < CLOSE_ET).to_numpy()
    ev["kind"] = np.where(on_session & pre, "BMO", np.where(on_session & during, "MKT", "AMC"))
    left, right = s.searchsorted(day, side="left"), s.searchsorted(day, side="right")
    react = np.where(pre, left, right)
    mkt = ev["kind"].eq("MKT").to_numpy()
    ev["react"] = react
    ev["eve"] = react - 1
    ev["alt_react"] = np.where(mkt, left, -1)
    ev["alt_eve"] = np.where(mkt, left - 1, -1)
    ok = (ev["react"] < len(s)) & (ev["eve"] >= 0)
    return ev[ok].reset_index(drop=True)


def load_events(tickers: list[str], sessions: pd.DatetimeIndex, verbose: bool = True) -> pd.DataFrame:
    rows = []
    for t in tickers:
        try:
            df = edgar_earnings(t)
        except RuntimeError:              # missing SEC_USER_AGENT for a download: stop and say so
            raise
        except Exception as e:            # one bad download shouldn't stop the test
            if verbose:
                print(f"[earnings] {t}: {e}")
            continue
        rows += [(t, pd.Timestamp(ts)) for ts in to_eastern(df["accepted"]).dropna()]
    return classify_events(pd.DataFrame(rows, columns=["ticker", "accepted"]), sessions)


def flag_panel(ev: pd.DataFrame, pos_col: str, index: pd.DatetimeIndex, cols, sel=None) -> pd.DataFrame:
    out = np.zeros((len(index), len(cols)), dtype=bool)
    col = pd.Index(cols).get_indexer(ev["ticker"])
    pos = ev[pos_col].to_numpy()
    ok = (col >= 0) & (pos >= 0) & (pos < len(index))
    if sel is not None:
        ok &= np.asarray(sel)
    out[pos[ok], col[ok]] = True
    return pd.DataFrame(out, index=index, columns=cols)


def value_panel(ev: pd.DataFrame, pos_cols: list[str], values: np.ndarray, index, cols) -> pd.DataFrame:
    """Float panel with `values` at each event's positions (NaN elsewhere; max if two land on one cell)."""
    out = np.full((len(index), len(cols)), np.nan)
    col = pd.Index(cols).get_indexer(ev["ticker"])
    for pc in pos_cols:
        pos = ev[pc].to_numpy()
        ok = (col >= 0) & (pos >= 0) & (pos < len(index)) & np.isfinite(values)
        cell = pd.DataFrame({"p": pos[ok], "c": col[ok], "v": values[ok]}).groupby(["p", "c"])["v"].max()
        if len(cell):
            p_, c_ = cell.index.get_level_values(0).to_numpy(), cell.index.get_level_values(1).to_numpy()
            out[p_, c_] = np.fmax(out[p_, c_], cell.to_numpy())
    return pd.DataFrame(out, index=index, columns=cols)


def forward_value(panel: pd.DataFrame, h: int) -> pd.DataFrame:
    """Largest non-missing value on any of d, d+1, ..., d+h-1 (the windows forward_any uses)."""
    return panel[::-1].rolling(h, min_periods=1).max()[::-1]


def intensities(ev: pd.DataFrame, p: dict[str, pd.DataFrame]) -> dict[str, np.ndarray]:
    """Range on a given session / the eve's close, divided by the stock's 22-day average range at the eve.
    react: the radar's reaction day. alt: the filing day (MKT only). next: the day after the reaction day."""
    tr, c, r22 = p["tr"].to_numpy(), p["close"].to_numpy(), p["r22"].to_numpy()
    col = p["close"].columns.get_indexer(ev["ticker"])
    n = len(tr)

    def one(react: np.ndarray, eve: np.ndarray) -> np.ndarray:
        out = np.full(len(ev), np.nan)
        ok = (col >= 0) & (eve >= 0) & (react >= 0) & (react < n)
        r, e, k = react[ok], eve[ok], col[ok]
        with np.errstate(divide="ignore", invalid="ignore"):
            out[ok] = tr[r, k] / c[e, k] / r22[e, k]
        return out

    react, eve = ev["react"].to_numpy(), ev["eve"].to_numpy()
    return {"react": one(react, eve), "alt": one(ev["alt_react"].to_numpy(), ev["alt_eve"].to_numpy()),
            "next": one(react + 1, eve)}


def dedupe_mask(ev: pd.DataFrame) -> np.ndarray:
    """True for the first filing of each report (later 2.02 filings within DEDUP sessions are repeats)."""
    keep = np.zeros(len(ev), dtype=bool)
    for _, g in ev.groupby("ticker", sort=False):
        last = -10 ** 9
        for i, e in zip(g.index[np.argsort(g["eve"].to_numpy(), kind="stable")], np.sort(g["eve"].to_numpy())):
            if e >= last + DEDUP:
                keep[i] = True
                last = e
    return keep


def history_term(ev: pd.DataFrame, log_int: np.ndarray, keep: np.ndarray, gm_log: float) -> np.ndarray:
    """For each event: shrunk average log intensity of the stock's EARLIER reports (kept reports whose eve is at
    least DEDUP sessions before this one, last MAX_HIST), minus the typical stock's (gm_log). 0 with no history."""
    x = np.zeros(len(ev))
    for _, g in ev.groupby("ticker", sort=False):
        order = g.index[np.argsort(g["eve"].to_numpy(), kind="stable")]
        past_eve, past_li = [], []
        for i in order:
            e = ev.at[i, "eve"]
            hist = [v for pe, v in zip(past_eve, past_li) if pe <= e - DEDUP][-MAX_HIST:]
            if hist:
                n = len(hist)
                x[i] = n / (n + SHRINK) * (float(np.mean(hist)) - gm_log)
            if keep[i] and np.isfinite(log_int[i]):
                past_eve.append(e)
                past_li.append(float(log_int[i]))
    return x


# ---------------------------------------------------------------- peers and market level

def peer_flags(earn: pd.DataFrame, dollar_vol: pd.DataFrame, groups: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """peer: another stock in the same group reports (flagged the same evening) and this one doesn't.
    big: such a reporting peer trades at least this stock's 20-day dollar volume (bellwether proxy)."""
    cols = earn.columns
    E = earn.to_numpy(dtype=bool)
    DV = dollar_vol.reindex(index=earn.index, columns=cols).to_numpy(dtype=float)
    peer, big = np.zeros_like(E), np.zeros_like(E)
    g = groups.reindex(cols)
    for _, members in g.dropna().groupby(g.dropna()):
        idx = cols.get_indexer(members.index)
        if len(idx) < 2:
            continue
        sub = E[:, idx]
        others = sub.sum(axis=1, keepdims=True) - sub
        pf = (others > 0) & ~sub
        mx = np.where(sub, DV[:, idx], -np.inf).max(axis=1, keepdims=True)
        with np.errstate(invalid="ignore"):
            bf = pf & (mx >= DV[:, idx])
        peer[:, idx], big[:, idx] = pf, bf
    return (pd.DataFrame(peer, index=earn.index, columns=cols),
            pd.DataFrame(big, index=earn.index, columns=cols))


def market_level(p: dict[str, pd.DataFrame], eligible: pd.DataFrame) -> pd.DataFrame:
    """log of the median 22-day range across eligible names, broadcast to every stock (known at the close)."""
    m = np.log(p["r22"].where(eligible).median(axis=1))
    return pd.DataFrame(np.repeat(m.to_numpy()[:, None], len(eligible.columns), axis=1),
                        index=eligible.index, columns=eligible.columns).fillna(0.0)


# ---------------------------------------------------------------- calendar (descriptive)

def calendar_flags(sessions: pd.DatetimeIndex) -> dict[str, pd.Series]:
    """Per session: half day (Dec 24, Jul 3, day after Thanksgiving), next to a market holiday (a weekday the
    market was closed), and the Dec 26-31 stretch. Holidays are read off the price calendar itself."""
    s = pd.DatetimeIndex(sessions).normalize()
    hol = pd.bdate_range(s[0], s[-1]).difference(s)
    before = np.zeros(len(s), dtype=bool)
    after = np.zeros(len(s), dtype=bool)
    for h in hol:
        i = int(s.searchsorted(h))          # first session after the holiday
        if i >= 1:
            before[i - 1] = True
        if i < len(s):
            after[i] = True
    before, after = pd.Series(before, index=s), pd.Series(after, index=s)
    hol_set = set(hol)
    thanks_fri = pd.Series([d.month == 11 and d.weekday() == 4 and (d - pd.Timedelta(days=1)) in hol_set
                            for d in s], index=s)
    half = pd.Series([(d.month == 12 and d.day == 24) or (d.month == 7 and d.day == 3) for d in s], index=s) | thanks_fri
    xmas = pd.Series([d.month == 12 and 26 <= d.day <= 31 for d in s], index=s)
    return {"half day": half, "next to a holiday": (before | after) & ~half, "Dec 26-31": xmas & ~half & ~before & ~after}


# ---------------------------------------------------------------- fitting (same model as vol_radar.py)
#
# vol_radar.fit() stacks every feature panel before sampling 400k rows. With up to 16 inputs on the S&P 1500
# that can take several GB, so this samples the (date, stock) cells first and gathers only those rows.
# Same OLS on the same logs and 0/1 (or numeric) extras, same rows rule (whole target window before `end`),
# so M0 matches the live radar's structure; small differences from vol_radar --test come from the random sample.

def _extra_array(d: pd.DataFrame, like: pd.DataFrame) -> np.ndarray:
    a = d.reindex(index=like.index, columns=like.columns).to_numpy(dtype=float, na_value=np.nan)
    return np.nan_to_num(a, nan=0.0)


def sample_rows(p, eligible, y, end, h, extras, n=400_000, seed=0):
    idx = y.index[y.index < end]
    cut = idx[-(h + 1)] if len(idx) > h else idx[0]
    rows = int(y.index.get_loc(cut)) + 1
    ok = eligible.to_numpy()[:rows] & (np.nan_to_num(y.to_numpy(dtype=float)[:rows], nan=0.0) > 0)
    har = {k: p[k].to_numpy(dtype=float)[:rows] for k in HAR_FEATURES}
    for a in har.values():
        ok &= np.nan_to_num(a, nan=0.0) > 0
    ri, ci = np.nonzero(ok)
    if len(ri) > n:
        pick = np.random.default_rng(seed).choice(len(ri), n, replace=False)
        ri, ci = ri[pick], ci[pick]
    keys = list(HAR_FEATURES) + list((extras or {}).keys())
    X = np.column_stack([np.ones(len(ri))] + [np.log(har[k][ri, ci]) for k in HAR_FEATURES]
                        + [_extra_array(d, y)[:rows][ri, ci] for d in (extras or {}).values()])
    yv = np.log(y.to_numpy(dtype=float)[:rows][ri, ci])
    return X, yv, keys


def linear(p, eligible, coef: np.ndarray, extras) -> pd.DataFrame:
    """coef[0] + sum coef_j * x_j over the full panel, one input at a time (log HAR inputs, raw extras)."""
    el = eligible.to_numpy()
    out = np.full(el.shape, coef[0], dtype=float)
    for b, k in zip(coef[1:1 + len(HAR_FEATURES)], HAR_FEATURES):
        out += b * np.log(np.clip(p[k].to_numpy(dtype=float), 1e-6, None))
    for b, d in zip(coef[1 + len(HAR_FEATURES):], (extras or {}).values()):
        out += b * _extra_array(d, eligible)
    out[~el] = np.nan
    return pd.DataFrame(out, index=eligible.index, columns=eligible.columns)


def fit_model(p, eligible, y, end, h, extras, n=400_000, seed=0) -> dict:
    """OLS of log forward range (like vol_radar.fit) plus the uncertainty model (like vol_radar.fit_dist)."""
    X, yv, keys = sample_rows(p, eligible, y, end, h, extras, n, seed)
    beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
    e = yv - X @ beta
    gamma, *_ = np.linalg.lstsq(X, np.abs(e), rcond=None)
    s = np.clip(X @ gamma, Z_GRID[0], Z_GRID[-1])
    return {"beta": beta, "keys": keys, "dist": Dist(beta, keys, gamma, e / s), "gamma": gamma}


def forecast(m: dict, p, eligible, extras) -> dict[str, pd.DataFrame]:
    mu = linear(p, eligible, m["beta"], extras)
    s = linear(p, eligible, m["gamma"], extras).clip(lower=Z_GRID[0], upper=Z_GRID[-1])
    d = m["dist"]
    out = {"median_raw": np.exp(mu), "mean": d.mean(mu, s), "s": s, "mu": mu}
    for q in (0.10, 0.50, 0.90):
        out[f"p{int(q * 100)}"] = d.quantile(mu, s, q)
    return {k: v.where(eligible) for k, v in out.items()}


# ---------------------------------------------------------------- evaluation helpers

def night_ic(score: pd.DataFrame, y: pd.DataFrame, inwin: pd.DataFrame, dates) -> tuple[float, int]:
    """Average daily rank correlation between forecast and realized range among names WITH earnings in the
    window (days with at least MIN_NIGHT of them): can the model tell big earnings movers from small ones?"""
    w = inwin.loc[dates]
    s, r = score.loc[dates].where(w), y.loc[dates].where(w)
    m = s.notna() & r.notna()
    keep = m.sum(axis=1) >= MIN_NIGHT
    if not keep.any():
        return float("nan"), 0
    s, r = s.where(m)[keep], r.where(m)[keep]
    ic = s.rank(axis=1).corrwith(r.rank(axis=1), axis=1).dropna()
    return float(ic.mean()), int(len(ic))


def ratio(y: pd.DataFrame, fc: pd.DataFrame, mask: pd.DataFrame, dates) -> tuple[float, int]:
    m = (mask.loc[dates] & y.loc[dates].notna() & fc.loc[dates].notna())
    n = int(m.to_numpy().sum())
    if not n:
        return float("nan"), 0
    return float(y.loc[dates].where(m).stack().mean() / fc.loc[dates].where(m).stack().mean()), n


def build_features(p, eligible, ev, groups) -> dict[str, pd.DataFrame]:
    idx, cols = p["close"].index, p["close"].columns
    kinds = ev["kind"].to_numpy()
    F = {
        "earn": flag_panel(ev, "eve", idx, cols),
        "bmo": flag_panel(ev, "eve", idx, cols, kinds == "BMO"),
        "amc": flag_panel(ev, "eve", idx, cols, kinds == "AMC"),
        "mkt": flag_panel(ev, "eve", idx, cols, kinds == "MKT"),
        "mkt_prev": flag_panel(ev, "alt_eve", idx, cols, kinds == "MKT"),
    }
    it = intensities(ev, p)
    best = np.where(kinds == "MKT", np.fmax(it["react"], it["alt"]), it["react"])
    with np.errstate(divide="ignore", invalid="ignore"):
        log_int = np.log(best)
    log_int[~np.isfinite(log_int)] = np.nan
    keep = dedupe_mask(ev)
    eve_dates = idx[ev["eve"].to_numpy()]
    fit_rows = keep & (eve_dates < SPLIT) & np.isfinite(log_int)
    gm_log = float(np.nanmedian(log_int[fit_rows])) if fit_rows.any() else float(np.nanmedian(log_int))
    x = history_term(ev, log_int, keep, gm_log)
    F["hist"] = value_panel(ev, ["eve", "alt_eve"], x, idx, cols)
    peer, big = peer_flags(F["earn"], p["dollar_vol"], groups)
    F["peer"], F["peer_big"] = peer, big
    F["mkt_r22"] = market_level(p, eligible)
    F["_intens"], F["_gm_log"], F["_keep"] = it, gm_log, keep
    return F


def next_report_history(ev: pd.DataFrame, F: dict) -> pd.Series:
    """Live version of history_term for each stock's NEXT (not yet filed) report: shrunk average log intensity of
    its last MAX_HIST kept reports, minus the typical stock's. Used by vol_radar.py for upcoming reporters."""
    it, keep, gm = F["_intens"], F["_keep"], F["_gm_log"]
    kinds = ev["kind"].to_numpy()
    best = np.where(kinds == "MKT", np.fmax(it["react"], it["alt"]), it["react"])
    with np.errstate(divide="ignore", invalid="ignore"):
        li = np.log(best)
    ok = keep & np.isfinite(li)
    d = pd.DataFrame({"t": ev["ticker"].to_numpy()[ok], "e": ev["eve"].to_numpy()[ok], "li": li[ok]})
    out = {}
    for t, g in d.sort_values("e", kind="stable").groupby("t", sort=False):
        hist = g["li"].to_numpy()[-MAX_HIST:]
        n = len(hist)
        out[t] = n / (n + SHRINK) * (float(hist.mean()) - gm)
    return pd.Series(out, dtype=float)


def live_extras(F, p, h: int, last, window: pd.Series, when: pd.Series, hist_next: pd.Series) -> dict:
    """The adopted model (M2: timing split + own history + shock flags) with tonight's row filled from Yahoo:
    names reporting inside the window get earn_bmo or earn_amc (by Yahoo's time; unknown -> AMC, the two weights
    are nearly equal) and their own-history term. earn_mkt / earn_mkt_prev can't be known in advance (EDGAR only)."""
    ex = {k: v.copy() for k, v in extras_for(F, p, h)[MODELS[2]].items()}
    cols = p["close"].columns
    w = window.reindex(cols).fillna(False).astype(bool)
    bmo = w & when.reindex(cols).fillna("").eq("BMO")
    # OR with what EDGAR already knows for tonight (a report filed after today's close), so a name whose Yahoo
    # date has already rolled forward keeps its flag.
    ex["earn_bmo"].loc[last] = ex["earn_bmo"].loc[last].astype(bool).to_numpy() | bmo.to_numpy()
    ex["earn_amc"].loc[last] = ex["earn_amc"].loc[last].astype(bool).to_numpy() | (w & ~bmo).to_numpy()
    yahoo_hist = hist_next.reindex(cols).fillna(0.0).where(w, 0.0).to_numpy()
    ex["earn_hist"].loc[last] = np.where(w.to_numpy(), yahoo_hist, ex["earn_hist"].loc[last].to_numpy())
    return ex


def extras_for(F, p, h: int) -> dict[str, dict[str, pd.DataFrame]]:
    fa = lambda k: forward_any(F[k], h)
    shock = {k: p[k] for k in FLAGS}
    e0 = {"earn": fa("earn"), **shock}
    e1 = {"earn_bmo": fa("bmo"), "earn_amc": fa("amc"), "earn_mkt": fa("mkt"), "earn_mkt_prev": fa("mkt_prev"), **shock}
    e2 = {**e1, "earn_hist": forward_value(F["hist"], h).fillna(0.0)}
    e3 = {**e2, "peer": fa("peer"), "peer_big": fa("peer_big")}
    e4 = {**e3, "mkt_r22": F["mkt_r22"]}
    return dict(zip(MODELS, (e0, e1, e2, e3, e4)))


def timing_report(ev: pd.DataFrame, F, idx) -> None:
    it, keep = F["_intens"], F["_keep"]
    eve_dates = idx[ev["eve"].to_numpy()]
    print("\n=== Earnings timing (EDGAR 8-K Item 2.02 acceptance time, Eastern) ===")
    for tag, sel in [("2012-19", eve_dates < SPLIT), ("2020+", eve_dates >= SPLIT)]:
        k = ev.loc[sel & keep, "kind"].value_counts(normalize=True)
        print(f"  {tag}: {int((sel & keep).sum()):,} reports: before open {k.get('BMO', 0):.0%}, during market hours "
              f"{k.get('MKT', 0):.0%}, after close/off-hours {k.get('AMC', 0):.0%}")
    for kind in ("BMO", "AMC"):
        m = keep & ev["kind"].eq(kind).to_numpy()
        print(f"  {kind}: median range on the radar's reaction day {np.nanmedian(it['react'][m]):.2f}x normal, "
              f"day after {np.nanmedian(it['next'][m]):.2f}x")
    m = keep & ev["kind"].eq("MKT").to_numpy()
    if m.any():
        a, b = it["alt"][m], it["react"][m]
        ok = np.isfinite(a) & np.isfinite(b)
        print(f"  MKT ({int(m.sum()):,}): median range on the FILING day {np.nanmedian(a):.2f}x normal vs the next day "
              f"(where the radar puts the reaction) {np.nanmedian(b):.2f}x; filing day bigger in {np.mean(a[ok] > b[ok]):.0%}")
        print("  -> if the filing day is clearly bigger, most mid-day 8-Ks follow a pre-open press release and the live\n"
              "     earnings history is a day late for them (descriptive only; labels never use price outcomes)")


def run(p: dict[str, pd.DataFrame], eligible: pd.DataFrame, ev: pd.DataFrame, groups: pd.Series,
        top: int = 25, universe: str = "current") -> dict:
    idx = p["close"].index
    F = build_features(p, eligible, ev, groups)
    timing_report(ev, F, idx)
    print(f"  own-history term: typical stock's reaction-day range = {np.exp(F['_gm_log']):.2f}x its normal range (2012-19)")
    is_dates = idx[idx < SPLIT][300:]
    res = {}
    for h in HORIZONS:
        y = forward_range(p["high"], p["low"], p["close"], h).where(eligible)
        oos = idx[idx >= SPLIT][:-h]
        inwin = forward_any(F["earn"], h) & eligible
        share = inwin.sum(axis=1) / eligible.sum(axis=1).replace(0, np.nan)
        heavy = oos[(share.loc[oos] >= HEAVY[h]).to_numpy()]
        heavy_is = is_dates[(share.loc[is_dates] >= HEAVY[h]).to_numpy()]
        peer1 = F["peer"] & eligible
        pshare = peer1.sum(axis=1) / eligible.sum(axis=1).replace(0, np.nan)
        peer_days = oos[(pshare.loc[oos] >= PEER_HEAVY).to_numpy()]
        ex = extras_for(F, p, h)
        print(f"\n=== {h}-day range: OOS 2020+ {len(oos)} days, earnings-heavy {len(heavy)} days "
              f"(>= {HEAVY[h]:.1%} of names reporting in the window), peer-heavy {len(peer_days)} ===")
        rows, out, keep_fc = {}, {}, {}
        for name, e in ex.items():
            m = fit_model(p, eligible, y, SPLIT, h, e)
            fc = forecast(m, p, eligible, e)
            mu = fc["mu"]
            w = dict(zip(m["keys"], m["beta"][1:]))
            all_o = evaluate(mu, y, top, oos)
            hv = evaluate(mu, y, top, heavy) if len(heavy) else {}
            pr = evaluate(mu, y, top, peer_days) if len(peer_days) else {}
            ic, n_ic = night_ic(mu, y, inwin, oos)
            out[name] = {"w": w, "lift": all_o["lift"], "hit": all_o[f"top{top}_in_top10%"],
                         "lift_heavy": hv.get("lift", np.nan), "lift_peerdays": pr.get("lift", np.nan),
                         "night_ic": ic,
                         "lift_is": evaluate(mu, y, top, is_dates)["lift"],
                         "lift_heavy_is": evaluate(mu, y, top, heavy_is)["lift"] if len(heavy_is) else np.nan}
            # keep only the forecast panels used below (memory: each is a full dates x stocks frame)
            if name in (MODELS[0], MODELS[2]):
                keep_fc[name] = {"mean": fc["mean"]}
            elif name in (MODELS[3], MODELS[4]):
                keep_fc[name] = {k: fc[k] for k in ("mean", "median_raw", "p10", "p50", "p90")}
            del fc, mu
            rows[name] = {"lift OOS": all_o["lift"], "top10% OOS": all_o[f"top{top}_in_top10%"],
                          "lift heavy": out[name]["lift_heavy"], "lift peer days": out[name]["lift_peerdays"],
                          "earn-night IC": ic, "lift IS": out[name]["lift_is"], "lift heavy IS": out[name]["lift_heavy_is"]}
        print(pd.DataFrame(rows).T.to_string(formatters={
            "lift OOS": "{:.2f}x".format, "top10% OOS": "{:.0%}".format, "lift heavy": "{:.2f}x".format,
            "lift peer days": "{:.2f}x".format, "earn-night IC": "{:.3f}".format, "lift IS": "{:.2f}x".format,
            "lift heavy IS": "{:.2f}x".format}))
        w = out[MODELS[4]]["w"]
        print("  weights (M4, fitted 2012-19; flags as a range multiplier): " + ", ".join(
            f"{k} x{np.exp(v):.2f}" for k, v in w.items() if k.startswith(("earn_", "peer", "shock")) and k != "earn_hist")
            + f", earn_hist {w.get('earn_hist', np.nan):+.2f} (per unit of log history), mkt_r22 {w.get('mkt_r22', np.nan):+.2f}")
        # Peers: does the model WITHOUT a peer term under-forecast names whose peer reports, and does the term fix it?
        pmask = forward_any(F["peer"], h) & ~inwin & eligible
        pc = {}
        for name in (MODELS[2], MODELS[3]):
            mean = keep_fc[name]["mean"]
            r_all, _ = ratio(y, mean, eligible, oos)
            r_peer, n_peer = ratio(y, mean, pmask, oos)
            pc[name] = (r_peer / r_all, n_peer)
        out["peer_check"] = {"without": pc[MODELS[2]][0], "with": pc[MODELS[3]][0]}
        print(f"  peers ({pc[MODELS[2]][1]:,} OOS stock-days with a peer report, own report excluded): realized/forecast "
              f"relative to all stocks {pc[MODELS[2]][0]:.2f} without a peer term, {pc[MODELS[3]][0]:.2f} with it")
        # Earnings names: is the forecast honest for that night's reporters, before and after the history term?
        er = {name: ratio(y, keep_fc[name]["mean"], inwin, oos) for name in (MODELS[0], MODELS[2])}
        print(f"  reporters ({er[MODELS[0]][1]:,} OOS stock-days): realized/mean {er[MODELS[0]][0]:.2f} live model, "
              f"{er[MODELS[2]][0]:.2f} with own history")
        # Calibration: M3 (no regime term) vs M4 (with it), as forecast distributions.
        cal = {}
        for name in (MODELS[3], MODELS[4]):
            fc = keep_fc[name]
            for tag, dates in [("IS", is_dates), ("OOS", oos)]:
                c_all = calibration(fc, y, dates)
                c_top = calibration(fc, y, dates, rank=fc["median_raw"], top=top)
                cal[f"{name[:2]} {tag}"] = {"all: realized/mean": c_all["realized/mean"], "all: inside p10-p90": c_all["inside p10-p90"],
                                            f"top{top}: realized/mean": c_top["realized/mean"],
                                            f"top{top}: above p90": c_top["above p90"]}
            out[name]["cal"] = calibration(fc, y, oos)
            if h == 1 and name == MODELS[3]:
                out["holiday"] = {}
                nxt = pd.Series(idx, index=idx).shift(-1)
                for lab, flag in calendar_flags(idx).items():
                    tgt = nxt.map(flag).fillna(False).astype(bool)   # forecast date d targets session d+1
                    m = pd.DataFrame(np.repeat(tgt.to_numpy()[:, None], len(y.columns), axis=1), index=idx, columns=y.columns)
                    r_o, n_o = ratio(y, fc["mean"], m & eligible, oos)
                    r_i, n_i = ratio(y, fc["mean"], m & eligible, is_dates)
                    out["holiday"][lab] = (r_i, r_o, n_o)
                r_ao, _ = ratio(y, fc["mean"], eligible, oos)
                r_ai, _ = ratio(y, fc["mean"], eligible, is_dates)
                out["holiday"]["all days"] = (r_ai, r_ao, 0)
        print("  calibration (M3 = no regime term, M4 = with it):")
        print("  " + pd.DataFrame(cal).T.to_string(float_format=lambda v: f"{v:.2f}").replace("\n", "\n  "))
        del keep_fc, ex, y
        res[h] = out
    if "holiday" in res[1]:
        print("\n=== Holiday check (1-day, realized / forecast mean; descriptive, no model change) ===")
        for lab, (ri, ro, n) in res[1]["holiday"].items():
            print(f"  {lab:18s} IS {ri:.2f}   OOS {ro:.2f}" + (f"   ({n:,} stock-days OOS)" if n else ""))
    verdicts(res, universe)
    return res


def verdicts(res: dict, universe: str) -> dict:
    """Pre-registered rules (FINDINGS 2026-12-15). Each must pass on BOTH universes to count."""
    m0, m1, m2, m3, m4 = MODELS
    d = lambda h, a, b, k: res[h][b][k] - res[h][a][k]
    no_harm = lambda a, b: all(d(h, a, b, "lift") >= -0.01 for h in HORIZONS)
    v = {}
    v["H1 timing"] = ((d(1, m0, m1, "lift_heavy") >= 0.05 or (d(5, m0, m1, "lift_heavy") >= 0.03 and d(10, m0, m1, "lift_heavy") >= 0.03))
                      and no_harm(m0, m1))
    v["H2 own history"] = (d(1, m1, m2, "night_ic") >= 0.05 and res[1][m2]["w"].get("earn_hist", 0) > 0 and no_harm(m1, m2))
    pk = res[1]["peer_check"]
    v["H3 peers"] = (res[1][m3]["w"].get("peer", 0) > 0 and pk["without"] >= 1.05 and abs(pk["with"] - 1) <= 0.03
                     and no_harm(m2, m3))
    cal_ok = all(0.95 <= res[h][m4]["cal"]["realized/mean"] <= 1.05 and 0.75 <= res[h][m4]["cal"]["inside p10-p90"] <= 0.85
                 for h in HORIZONS)
    v["H4 regime"] = cal_ok
    print(f"\n=== Pre-registered verdicts, universe = {universe} (a rule counts only if it passes on BOTH universes) ===")
    for k, ok in v.items():
        print(f"  {k:16s} {'PASS' if ok else 'fail'} on {universe}")
    return v


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--universe", choices=["current", "pit500", "pit1500"], default="current")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--min-dollar-vol", type=float, default=20e6)
    ap.add_argument("--min-price", type=float, default=5.0)
    a = ap.parse_args()
    if not os.environ.get("SEC_USER_AGENT"):
        print("[catalyst] SEC_USER_AGENT is not set in this window. Cached EDGAR files still work; new downloads will stop.\n"
              '           PowerShell: $env:SEC_USER_AGENT = "bread-quant <your email>"')
    tickers, member_fn = universe_for(a.universe, sp1500())
    prices = load_prices(tickers, start="2012-01-01")
    p = panels(prices)
    eligible = (p["dollar_vol"] >= a.min_dollar_vol) & (p["close"] >= a.min_price)
    if member_fn is not None:
        member = member_fn(p["close"].index, p["close"].columns)
        coverage_report(member, p["close"])
        eligible &= member
    from bread.sectors import gics

    groups = gics()["sub_industry"]
    have = groups.reindex(p["close"].columns).notna().mean()
    print(f"[catalyst] universe {a.universe}: {len(p['close'].columns)} tickers, GICS group known for {have:.0%}")
    ev = load_events(list(p["close"].columns), p["close"].index)
    print(f"[catalyst] {len(ev):,} earnings filings from EDGAR for {ev['ticker'].nunique()} tickers")
    run(p, eligible, ev, groups, a.top, a.universe)
    print("\nlift = top-N range / average stock's range (OOS 2020+ unless marked IS). heavy = earnings-heavy days.\n"
          "earn-night IC = rank correlation of forecast vs realized among that night's reporters (ranking WITHIN earnings).\n"
          "Paste the whole output (both universes) into the thread; verdicts combine both runs.")


if __name__ == "__main__":
    main()
