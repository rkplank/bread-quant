"""Volatility radar: which stocks are likely to swing the most over the next 1, 5 and 10 days?

It says WHERE to look, never what to trade. Direction is hard to predict; the SIZE of moves is
not. Volatility clusters (big days follow big days), and it spikes around catalysts. Each evening
this ranks the S&P 1500 using only information known at today's close:

  atr_pct      14-day ATR as % of price           (how much it normally moves)
  r1, r5, r22  true range % over 1, 5, 22 days    (HAR volatility model inputs)
  rvol         today's volume / 20-day average    (attention)
  vol_regime   5-day vs 60-day volatility         (is volatility rising?)
  earn         reports inside the window          (SEC EDGAR history, Yahoo for upcoming dates)
  shock_d1     today was a shock: close-to-close move >= 2.5 ATR or volume >= 3x average
  shock_d23    a shock 1-2 sessions ago (today is day 2 or 3 of a move already in progress)

Targets (what a swing trader feels), as % of today's close:
  1-day   tomorrow's true range
  5-day   highest high minus lowest low over the next 5 sessions (gap from today's close included)
  10-day  same over the next 10 sessions

Each horizon gets its own HAR model (OLS on logs), fitted on 2012-2019 only and judged on 2020+,
against simply sorting by ATR%.

Survivorship: `--universe pit500` tests on point-in-time S&P 500 membership (a stock counts only
on days it was in the index, including names that later crashed out or were delisted, where Yahoo
still has prices). `pit1500` adds today's S&P 400/600 members (no free history for those, so that
part is still survivorship-biased). The live list always uses today's S&P 1500.

Usage:
    python vol_radar.py --test                     # out-of-sample check, today's members
    python vol_radar.py --test --universe pit500   # same on point-in-time S&P 500 (survivorship fix)
    python vol_radar.py                            # tonight's list for tomorrow (run after the close)
    python vol_radar.py --horizon 5                # rank by expected 5-day swing instead
    python vol_radar.py --top 30 --earnings        # also show next earnings dates for the list
    python vol_radar.py --log-iv 100               # also log implied vol for the top 100 (forward test)
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from bread.data import load_prices
from bread.universe import sp1500

FEATURES = ["atr_pct", "range_exp", "rvol", "vol_regime", "abs_move"]
HAR_FEATURES = ["r1", "r5", "r22", "rvol", "vol_regime"]
FLAGS = ["shock_d1", "shock_d23"]
HORIZONS = (1, 5, 10)
SPLIT = pd.Timestamp("2020-01-01")
SHOCK_ATR = 2.5      # close-to-close move, in ATRs (yesterday's ATR), that counts as a shock
SHOCK_RVOL = 3.0     # or volume at least this many times the 20-day average


def forward_range(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, h: int) -> pd.DataFrame:
    """(max high - min low) over the next h sessions, with today's close included, / today's close.
    For h = 1 this is tomorrow's true range / today's close."""
    hi = high[::-1].rolling(h, min_periods=h).max()[::-1].shift(-1)
    lo = low[::-1].rolling(h, min_periods=h).min()[::-1].shift(-1)
    return (np.maximum(hi, close) - np.minimum(lo, close)) / close


def forward_any(flag: pd.DataFrame, h: int) -> pd.DataFrame:
    """True on d if flag is True on any of d, d+1, ..., d+h-1 (e.g. earnings inside the window)."""
    f = flag.astype(float)
    return f[::-1].rolling(h, min_periods=1).max()[::-1] > 0


def panels(prices: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    f = {k: pd.DataFrame({t: d[k] for t, d in prices.items()}).sort_index() for k in ("Open", "High", "Low", "Close", "Volume")}
    c, h, l, v = f["Close"], f["High"], f["Low"], f["Volume"]
    pc = c.shift(1)
    tr = np.maximum(h - l, np.maximum((h - pc).abs(), (l - pc).abs()))
    atr = tr.rolling(14, min_periods=14).mean()
    ret = c.pct_change(fill_method=None)
    rvol = v / v.rolling(20, min_periods=20).mean().shift(1)
    move_atr = (c - pc) / atr.shift(1)                       # signed, vs yesterday's ATR
    shock = (move_atr.abs() >= SHOCK_ATR) | (rvol >= SHOCK_RVOL)
    out = {
        "close": c, "high": h, "low": l, "tr": tr, "atr": atr,
        "atr_pct": atr / c,
        "range_exp": (h - l) / atr,
        "rvol": rvol,
        "vol_regime": ret.rolling(5).std() / ret.rolling(60).std(),
        "abs_move": ret.abs() * c / atr,
        "move_atr": move_atr,
        "dollar_vol": (c * v).rolling(20).mean(),
        # HAR-style inputs: average true range (% of price) over 1, 5 and 22 days.
        "r1": tr / c,
        "r5": (tr / c).rolling(5).mean(),
        "r22": (tr / c).rolling(22).mean(),
        # Move already in progress: day 1 = shock today, day 2-3 = shock in the last 2 sessions.
        "shock_d1": shock,
        "shock_d23": (shock.shift(1, fill_value=False) | shock.shift(2, fill_value=False)) & ~shock,
    }
    out["next_range_pct"] = tr.shift(-1) / c                 # kept for earnings_check.py
    return out


def score(p: dict[str, pd.DataFrame], eligible: pd.DataFrame) -> pd.DataFrame:
    ranks = [p[k].where(eligible).rank(axis=1, pct=True) for k in FEATURES]
    return sum(ranks) / len(ranks)


def _design(p, eligible, extras: dict[str, pd.DataFrame] | None, positive_only: bool):
    cols, keys = [], []
    for k in HAR_FEATURES:
        x = p[k].where(eligible & (p[k] > 0)) if positive_only else p[k].where(eligible).clip(lower=1e-6)
        cols.append(np.log(x))
        keys.append(k)
    for k, d in (extras or {}).items():
        cols.append(d.reindex_like(p["close"]).fillna(False).astype(float).where(eligible))
        keys.append(k)
    return cols, keys


def fit(p, eligible, y: pd.DataFrame, end: pd.Timestamp, h: int = 1,
        extras: dict[str, pd.DataFrame] | None = None, n: int = 400_000, seed: int = 0) -> tuple[np.ndarray, list[str]]:
    """OLS of log(forward range) on log HAR features (+ 0/1 extras). Only rows whose whole
    target window ends before `end` are used, so nothing from the test period leaks in."""
    idx = y.index[y.index < end]
    cut = idx[-(h + 1)] if len(idx) > h else idx[0]
    cols, keys = _design(p, eligible, extras, positive_only=True)
    cols = [c.loc[:cut].stack() for c in cols]
    yy = np.log(y.where(eligible & (y > 0)).loc[:cut].stack())
    df = pd.concat(cols + [yy], axis=1, keys=keys + ["y"]).replace([np.inf, -np.inf], np.nan).dropna()
    if len(df) > n:
        df = df.sample(n, random_state=seed)
    X = np.column_stack([np.ones(len(df)), df[keys].to_numpy()])
    beta, *_ = np.linalg.lstsq(X, df["y"].to_numpy(), rcond=None)
    return beta, keys


def predict(p, eligible, beta: np.ndarray, extras: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """Expected log forward range (exp() of it is the typical range, as a fraction of price)."""
    cols, _ = _design(p, eligible, extras, positive_only=False)
    out = beta[0]
    for b, c in zip(beta[1:], cols):
        out = out + b * c
    return out


def evaluate(sc: pd.DataFrame, target: pd.DataFrame, top: int, mask_dates) -> dict:
    sc, y = sc.loc[mask_dates], target.loc[mask_dates]
    m = sc.notna() & y.notna()
    keep = m.sum(axis=1) >= 200
    sc, y = sc.where(m)[keep], y.where(m)[keep]
    ic = sc.rank(axis=1).corrwith(y.rank(axis=1), axis=1).dropna()
    pick = sc.rank(axis=1, ascending=False, method="first") <= top
    top_mean = y.where(pick).mean(axis=1)
    all_mean = y.mean(axis=1)
    big = y.ge(y.quantile(0.9, axis=1), axis=0)
    hit = (big & pick).sum(axis=1) / pick.sum(axis=1)
    return {
        "days": int(keep.sum()), "rank_corr (IC)": ic.mean(),
        f"top{top}_range": top_mean.mean(), "avg_stock_range": all_mean.mean(),
        "lift": top_mean.mean() / all_mean.mean(),
        f"top{top}_in_top10%": hit.mean(),
    }


def universe_for(name: str, tickers_current: list[str]):
    """-> (tickers to load, function(dates, columns) -> membership mask or None)."""
    if name == "current":
        return tickers_current, None
    from bread.universe import sp500_ever, sp500_history, sp500_membership

    hist = sp500_history()
    ever = sp500_ever("2011-01-01", hist)
    latest500 = set(hist["tickers"].iloc[-1])
    small_mid = [t for t in tickers_current if t not in latest500]
    tickers = sorted(set(ever) | (set(small_mid) if name == "pit1500" else set()))

    def mask(dates, cols):
        m = sp500_membership(dates, list(cols), hist).reindex(columns=cols, fill_value=False)
        if name == "pit1500":
            m.loc[:, [c for c in small_mid if c in m.columns]] = True
        return m
    return tickers, mask


def coverage_report(member: pd.DataFrame, close: pd.DataFrame) -> None:
    has = close.reindex_like(member).notna() & member
    n_mem, n_has = member.sum(axis=1), has.sum(axis=1)
    for tag, sel in [("2012-19", member.index < SPLIT), ("2020+", member.index >= SPLIT)]:
        print(f"[universe] {tag}: avg {n_mem[sel].mean():.0f} members/day, {n_has[sel].mean():.0f} with Yahoo prices "
              f"({n_has[sel].sum() / max(n_mem[sel].sum(), 1):.0%} of member-days)")
    never = [t for t in member.columns if member[t].any() and not has[t].any()]
    print(f"[universe] {len(never)} past members have no Yahoo data at all (mostly delisted), e.g. {', '.join(never[:12])}")


def fmt_table(df: pd.DataFrame, top: int) -> str:
    return df.to_string(formatters={
        "rank_corr (IC)": "{:.2f}".format, f"top{top}_range": "{:.1%}".format,
        "avg_stock_range": "{:.1%}".format, "lift": "{:.2f}x".format,
        f"top{top}_in_top10%": "{:.0%}".format, "days": "{:.0f}".format})


def run_test(p, eligible, earn, top: int) -> None:
    is_dates = p["close"].index[p["close"].index < SPLIT][300:]
    for h in HORIZONS:
        y = forward_range(p["high"], p["low"], p["close"], h).where(eligible)
        oos_dates = y.index[y.index >= SPLIT][:-h]
        ex_e = {"earn": forward_any(earn.reindex_like(p["close"]).fillna(False), h)} if earn is not None else {}
        ex_f = {**ex_e, **{k: p[k] for k in FLAGS}}
        models = []
        b0, _ = fit(p, eligible, y, SPLIT, h)
        models.append(("HAR", predict(p, eligible, b0)))
        if ex_e:
            be, _ = fit(p, eligible, y, SPLIT, h, ex_e)
            pe = predict(p, eligible, be, ex_e)
            models.append(("HAR + earnings", pe))
        bf, kf = fit(p, eligible, y, SPLIT, h, ex_f)
        models.append(("HAR + earn + in-progress" if ex_e else "HAR + in-progress", predict(p, eligible, bf, ex_f)))
        if h == 1:
            models.append(("equal-weight ranks", score(p, eligible)))
        models.append(("ATR% alone", p["atr_pct"].where(eligible)))

        print(f"\n=== {h}-day range ({'tomorrow' if h == 1 else f'high-low over the next {h} sessions'}) ===")
        print("weights (fitted 2012-19): " + ", ".join(f"{k} {b:+.2f}" for k, b in zip(["const"] + kf, bf)))
        for k in [k for k in ("earn", *FLAGS) if k in kf]:
            b = bf[1 + kf.index(k)]
            print(f"  {k}: range about {np.exp(b):.2f}x what the rest of the model expects")
        rows = {}
        for name, s in models:
            for tag, dates in [("IS 2012-19", is_dates), ("OOS 2020+", oos_dates)]:
                rows[f"{name} | {tag}"] = evaluate(s, y, top, dates)
        print(fmt_table(pd.DataFrame(rows).T, top))

        # Does "move in progress" add anything the base model misses? Realized / expected range, OOS.
        base = pe if ex_e else models[0][1]
        exp_r = np.exp(base).where(y.notna()).loc[oos_dates]
        yo = y.loc[oos_dates]
        def ratio(mask):
            mask = mask.reindex_like(yo).fillna(False) & yo.notna()
            return yo.where(mask).stack().mean() / exp_r.where(mask).stack().mean(), int(mask.values.sum())
        r_all, _ = ratio(eligible.loc[oos_dates])
        for k, label in [("shock_d1", "shock today (day 1)"), ("shock_d23", "day 2-3 after a shock")]:
            r_k, n_k = ratio(p[k].loc[oos_dates] & eligible.loc[oos_dates])
            print(f"  OOS {label}: realized/expected {r_k:.2f} vs {r_all:.2f} for all stocks ({n_k:,} stock-days; "
                  f"avg range {yo.where(p[k].loc[oos_dates]).stack().mean():.1%} vs {yo.stack().mean():.1%})")
    print("\nlift = how much bigger the top picks' range was than the average stock's over the same window.\n"
          "top_in_top10% = share of picks that landed in that window's top 10% of movers (random = 10%).\n"
          "realized/expected above the all-stocks figure = the base model underrates that group.\n"
          "A model must beat 'ATR% alone' out of sample to be worth more than a simple volatility sort.")


def in_progress_label(p, t: str, last) -> str:
    i = p["close"].index.get_loc(last)
    for back in (0, 1, 2):
        d = p["close"].index[i - back]
        if bool(p["shock_d1"].at[d, t]):
            m = p["move_atr"].at[d, t]
            r = p["close"].at[d, t] / p["close"].iat[i - back - 1, p["close"].columns.get_loc(t)] - 1
            kind = ("crash" if r < 0 else "surge") if abs(m) >= SHOCK_ATR else "vol spike"
            return f"day {back + 1}: {kind} {r:+.0%}, {p['rvol'].at[d, t]:.0f}x vol"
    return ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--universe", choices=["current", "pit500", "pit1500"], default="current",
                    help="test universe: today's S&P 1500, point-in-time S&P 500, or PIT 500 + today's 400/600")
    ap.add_argument("--horizon", type=int, choices=HORIZONS, default=1, help="live list: rank by 1-, 5- or 10-day range")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--min-dollar-vol", type=float, default=20e6)
    ap.add_argument("--min-price", type=float, default=5.0)
    ap.add_argument("--earnings", action="store_true", help="look up next earnings dates (slower)")
    ap.add_argument("--with-earnings", action="store_true",
                    help="(default when SEC_USER_AGENT is set) add earnings dates as a model feature")
    ap.add_argument("--no-earnings", action="store_true", help="skip the earnings feature (faster, weaker)")
    ap.add_argument("--log-iv", type=int, default=0, metavar="N",
                    help="also log options-implied vol for the top N names to tracker/iv_log.csv (e.g. 100)")
    a = ap.parse_args()
    if a.no_earnings:
        a.with_earnings = False
    elif os.environ.get("SEC_USER_AGENT"):
        a.with_earnings = True       # HAR + earnings won out of sample (lift 2.62x vs 2.35x), so it's the default
    elif not a.with_earnings:
        print("[radar] SEC_USER_AGENT not set: running without the earnings feature (weaker). See README.")
    if not a.test and a.universe != "current":
        print("[radar] the live list always uses today's S&P 1500; --universe only applies to --test")
        a.universe = "current"

    tickers, member_fn = universe_for(a.universe, sp1500())
    prices = load_prices(tickers, start="2012-01-01")
    p = panels(prices)
    eligible = (p["dollar_vol"] >= a.min_dollar_vol) & (p["close"] >= a.min_price)
    if member_fn is not None:
        member = member_fn(p["close"].index, p["close"].columns)
        coverage_report(member, p["close"])
        eligible &= member
    earn = None
    if a.with_earnings:
        from bread.earnings import earnings_panel
        earn = earnings_panel(list(p["close"].columns), p["close"].index).reindex_like(p["close"]).fillna(False)

    if a.test:
        print(f"[radar] test universe: {a.universe}, top {a.top}, fit 2012-19, judge 2020+")
        run_test(p, eligible, earn, a.top)
        return

    # Live list: one model per horizon, refitted on all history.
    last = p["close"].index[-1]
    end = last + pd.Timedelta(days=1)
    sessions = pd.bdate_range(last + pd.Timedelta(days=1), periods=max(HORIZONS))
    live_earn, tonight, window = {}, None, {}
    if earn is not None:
        from bread.earnings import reports_within, upcoming_earnings
        pools = []
        for h in (1, max(HORIZONS)):
            y = forward_range(p["high"], p["low"], p["close"], h)
            b, _ = fit(p, eligible, y, end, h)
            pools.append(predict(p, eligible, b).loc[last].dropna().nlargest(200).index)
        pool = pools[0].union(pools[1])                     # Yahoo lookups only for these names
        up = upcoming_earnings(list(pool), last)
        for h in HORIZONS:
            window[h] = reports_within(up, last, sessions[:h]).reindex(p["close"].columns).fillna(False)
        tonight = window[1]
    exp = {}
    for h in HORIZONS:
        y = forward_range(p["high"], p["low"], p["close"], h)
        ex = {k: p[k] for k in FLAGS}
        if earn is not None:
            ex = {"earn": forward_any(earn, h), **ex}
        b, keys = fit(p, eligible, y, end, h, ex)
        # Tonight's earnings come from Yahoo (EDGAR only knows a report once it's filed).
        if earn is not None:
            ex["earn"] = ex["earn"].copy()
            ex["earn"].loc[last] = window[h].reindex(ex["earn"].columns).fillna(False).to_numpy()
        exp[h] = np.exp(predict(p, eligible, b, ex).loc[last])
    rank_by = exp[a.horizon].dropna()
    s = rank_by.nlargest(a.top)

    def table(names) -> pd.DataFrame:
        names = list(names)
        out = pd.DataFrame({
            "expected_range": (exp[1][names] * 100).round(1).astype(str) + "%",
            "exp_5d": (exp[5][names] * 100).round(1).astype(str) + "%",
            "exp_10d": (exp[10][names] * 100).round(1).astype(str) + "%",
            "price": p["close"].loc[last, names].round(2),
            "ATR%": (p["atr_pct"].loc[last, names] * 100).round(1),
            "today_range/ATR": p["range_exp"].loc[last, names].round(1),
            "rvol": p["rvol"].loc[last, names].round(1),
            "today_move": (p["close"].loc[last, names] / p["close"].shift(1).loc[last, names] - 1).map("{:+.1%}".format),
        }, index=names)
        if tonight is not None:
            out["reports_tonight"] = tonight[names].map({True: "YES", False: ""})
            out["earn_10d"] = window[10][names].map({True: "yes", False: ""})
        out["in_progress"] = [in_progress_label(p, t, last) for t in names]
        return out

    out = table(s.index)
    if a.earnings:
        import yfinance as yf
        dates = {}
        for t in out.index:
            try:
                ed = yf.Ticker(t).get_earnings_dates(limit=4)
                fut = ed.index[ed.index.tz_convert(None) >= last] if ed is not None else []
                dates[t] = str(min(fut).date()) if len(fut) else ""
            except Exception:
                dates[t] = "?"
        out["next_earnings"] = pd.Series(dates)
    pd.set_option("display.width", 250)
    what = "expected movers" if a.horizon == 1 else f"expected {a.horizon}-day swings"
    print(f"Volatility radar for the session after {last.date()} (top {a.top} {what}):")
    print(out.to_string())

    # Moves already in progress: day 2-3 after a crash, surge or volume spike, ranked by 5-day range.
    flagged = p["shock_d23"].loc[last] & eligible.loc[last]
    prog = exp[5][flagged[flagged].index].dropna().nlargest(15)
    if len(prog):
        print(f"\nMoves in progress (day 2-3 after a shock), ranked by expected 5-day range:")
        print(table(prog.index).to_string())
    # Watch view: group lookalikes, set earnings-gap names apart, write tomorrow's plan file.
    from bread.radar_log import save_list
    from bread.watchview import LOOKBACK, cluster, plan_markdown, view, write_plan
    names = list(s.index)
    all_rets = p["close"].pct_change(fill_method=None).iloc[-LOOKBACK:]
    market = all_rets.where(eligible.iloc[-LOOKBACK:]).mean(axis=1)    # equal-weight liquid S&P 1500
    groups = cluster(all_rets[names], names, market=market)
    gap = tonight.reindex(names).fillna(False) if tonight is not None else pd.Series(False, index=names)
    trade, gaps = view(out, gap, groups)
    session = pd.bdate_range(last + pd.Timedelta(days=1), periods=1)[0].date()
    print(f"\nWatch view for {session}: {len(trade)} independent ideas among the top {len(names)}"
          f" (grouped when 60-day market-adjusted return correlation >= 0.4 with every member; best non-earnings name shown per group):")
    cols = [c for c in ["group", "names_in_group", "expected_range", "exp_5d", "price", "ATR%", "today_move",
                        "in_progress", "also"] if c in trade]
    print(trade[cols].to_string())
    if tonight is None:
        print("  (earnings off: gap names can't be separated. Set SEC_USER_AGENT.)")
    elif len(gaps):
        print(f"\nEarnings gap names (report tonight, watch only; most of the range is the opening gap): "
              + ", ".join(f"{t} {r['expected_range']}" for t, r in gaps.iterrows()))
    plan = Path(__file__).resolve().parent / "scout" / f"plan-{session}.md"
    write_plan(plan, plan_markdown(str(session), trade, gaps))
    print(f"[radar] plan file: scout/{plan.name}. Fill in BIAS and INVALIDATION for each name tonight.")

    # Save tonight's list so radar_score.py can grade it after the next session.
    save_list(pd.DataFrame({
        "ticker": names, "group": groups.values, "exp_1d": exp[1][names].values, "exp_5d": exp[5][names].values,
        "exp_10d": exp[10][names].values,
        "reports_tonight": tonight[names].values if tonight is not None else "",
    }), str(last.date()), "radar" if a.horizon == 1 else f"radar_{a.horizon}d")
    print(f"[radar] saved the top {len(names)} to tracker/radar_lists.csv (score them tomorrow: python radar_score.py)")
    if a.log_iv:
        from bread.iv import log_iv
        names = exp[1].dropna().nlargest(a.log_iv).index
        radar = pd.DataFrame({
            "price": p["close"].loc[last, names], "exp_1d": exp[1][names], "exp_5d": exp[5][names],
            "exp_10d": exp[10][names], "atr_pct": p["atr_pct"].loc[last, names],
            "reports_10d": window[10][names] if window else np.nan,
        }, index=names)
        print(f"\n[iv] fetching option chains for the top {len(names)} names (~1-2 min)...")
        log_iv(radar, last)
    print("\nexpected_range = tomorrow's high-low (incl. gap); exp_5d / exp_10d = high-low over the next 5 / 10 sessions.\n"
          "These are expected to MOVE, not to go up. Direction and timing come from the morning plan:"
          " in_play.py at 9:36, then your chart (VWAP, opening range, EMAs) and a plan card.")


if __name__ == "__main__":
    main()
