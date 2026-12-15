"""Volatility radar: which stocks are likely to swing the most over the next 1, 5 and 10 days?

It says WHERE to look, never what to trade. Direction is hard to predict; the SIZE of moves is
not. Volatility clusters (big days follow big days), and it spikes around catalysts. Each evening
this ranks the S&P 1500 using only information known at today's close:

  atr_pct      14-day ATR as % of price           (how much it normally moves)
  r1, r5, r22  true range % over 1, 5, 22 days    (HAR volatility model inputs)
  rvol         today's volume / 20-day average    (attention)
  vol_regime   5-day vs 60-day volatility         (is volatility rising?)
  earn         reports inside the window, split by timing (before open / after close / mid-session),
               plus the stock's own past earnings moves (since 2026-12-15; SEC EDGAR history, Yahoo upcoming)
  shock_d1     today was a shock: close-to-close move >= 2.5 ATR or volume >= 3x average
  shock_d23    a shock 1-2 sessions ago (today is day 2 or 3 of a move already in progress)

Targets (what a swing trader feels), as % of today's close:
  1-day   tomorrow's true range
  5-day   highest high minus lowest low over the next 5 sessions (gap from today's close included)
  10-day  same over the next 10 sessions

Each horizon gets its own HAR model (OLS on logs), fitted on 2012-2019 only and judged on 2020+,
against simply sorting by ATR%.

Forecast distribution (since 2026-12-15): exp(log forecast) is a median-type number, below the average
range. The list now shows the MEAN and an 80% band (p10-p90): a second regression predicts how uncertain
each name's forecast is, and the band uses the fit period's actual error distribution. `--test` reports
calibration (realized/mean, band coverage, by forecast decile); radar_score.py tracks it live. The
ranking still uses the original point forecast until a ranking variant wins out of sample.

Scope: size of moves only. Direction is deliberately not modelled (FINDINGS 2026-12-15).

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


def _rows(p, eligible, y, end, h, extras, n, seed):
    """Training rows: log HAR features (+ 0/1 extras) and log forward range, for windows that end before `end`."""
    idx = y.index[y.index < end]
    cut = idx[-(h + 1)] if len(idx) > h else idx[0]
    cols, keys = _design(p, eligible, extras, positive_only=True)
    cols = [c.loc[:cut].stack() for c in cols]
    yy = np.log(y.where(eligible & (y > 0)).loc[:cut].stack())
    df = pd.concat(cols + [yy], axis=1, keys=keys + ["y"]).replace([np.inf, -np.inf], np.nan).dropna()
    if len(df) > n:
        df = df.sample(n, random_state=seed)
    return df, keys


def fit(p, eligible, y: pd.DataFrame, end: pd.Timestamp, h: int = 1,
        extras: dict[str, pd.DataFrame] | None = None, n: int = 400_000, seed: int = 0) -> tuple[np.ndarray, list[str]]:
    """OLS of log(forward range) on log HAR features (+ 0/1 extras). Only rows whose whole
    target window ends before `end` are used, so nothing from the test period leaks in."""
    df, keys = _rows(p, eligible, y, end, h, extras, n, seed)
    X = np.column_stack([np.ones(len(df)), df[keys].to_numpy()])
    beta, *_ = np.linalg.lstsq(X, df["y"].to_numpy(), rcond=None)
    return beta, keys


def predict(p, eligible, beta: np.ndarray, extras: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """Expected log forward range. exp() of it is roughly the MEDIAN range, not the mean: the mean of a
    log-model forecast is higher by the spread of the errors (see fit_dist / Dist.mean)."""
    cols, _ = _design(p, eligible, extras, positive_only=False)
    out = beta[0]
    for b, c in zip(beta[1:], cols):
        out = out + b * c
    return out


# ---- Forecast distribution (calibration) ------------------------------------------------------------
# The point forecast exp(mu) is a median-type number. For sizing you need the spread too, and to check
# calibration ("when it says 8%, do those names average 8%?") you need the mean. Errors in log range
# are not the same size for every stock (earnings nights and small caps are less predictable), so a
# second regression predicts each name's typical absolute error s from the same inputs. Quantiles and
# the mean come from the EMPIRICAL distribution of standardized errors e / s in the fit period, so no
# normal-distribution assumption is baked in.
Z_GRID = np.linspace(0.02, 2.5, 125)
QUANTS = (0.10, 0.50, 0.90)


class Dist:
    """Fitted distribution model for one horizon: log range ~ mu + s * z, z drawn from fit-period errors."""

    def __init__(self, beta, keys, gamma, z: np.ndarray):
        self.beta, self.keys, self.gamma = beta, keys, gamma
        self.zq = {q: float(np.quantile(z, q)) for q in QUANTS}
        zz = z[np.isfinite(z)]
        # Trim the 0.1% extremes: a handful of bad price rows (or rows where s hit its floor) give z of 50+, and
        # exp(s * z) then blows the mean up to thousands of percent (seen live Dec 15, 5-day column).
        lo, hi = np.quantile(zz, [0.001, 0.999])
        zz = np.clip(zz, lo, hi)
        self.mean_factor = np.array([np.mean(np.exp(s * zz)) for s in Z_GRID])   # E[exp(s z)] by s

    def mu(self, p, eligible, extras=None) -> pd.DataFrame:
        return predict(p, eligible, self.beta, extras)

    def s(self, p, eligible, extras=None) -> pd.DataFrame:
        return predict(p, eligible, self.gamma, extras).clip(lower=Z_GRID[0], upper=Z_GRID[-1])

    def quantile(self, mu, s, q: float):
        return np.exp(mu + s * self.zq[q])

    def mean(self, mu, s):
        f = np.interp(np.asarray(s, dtype=float), Z_GRID, self.mean_factor)
        return np.exp(mu) * (pd.DataFrame(f, index=s.index, columns=s.columns) if isinstance(s, pd.DataFrame)
                             else pd.Series(f, index=getattr(s, "index", None)))

    def forecast(self, p, eligible, extras=None) -> dict[str, pd.DataFrame]:
        mu, s = self.mu(p, eligible, extras), self.s(p, eligible, extras)
        out = {"median_raw": np.exp(mu), "mean": self.mean(mu, s), "s": s}
        for q in QUANTS:
            out[f"p{int(q * 100)}"] = self.quantile(mu, s, q)
        return out


def fit_dist(p, eligible, y: pd.DataFrame, end: pd.Timestamp, h: int = 1,
             extras: dict[str, pd.DataFrame] | None = None, n: int = 400_000, seed: int = 0) -> Dist:
    """fit() plus a model of each name's forecast uncertainty, on the same rows (fit period only)."""
    df, keys = _rows(p, eligible, y, end, h, extras, n, seed)
    X = np.column_stack([np.ones(len(df)), df[keys].to_numpy()])
    yv = df["y"].to_numpy()
    beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
    e = yv - X @ beta
    gamma, *_ = np.linalg.lstsq(X, np.abs(e), rcond=None)
    s = np.clip(X @ gamma, Z_GRID[0], Z_GRID[-1])
    return Dist(beta, keys, gamma, e / s)


def calibration(fc: dict[str, pd.DataFrame], y: pd.DataFrame, dates, rank: pd.DataFrame | None = None,
                top: int = 25) -> dict:
    """How honest the forecast distribution is on `dates`. Targets: realized/mean 1.00, realized/median
    about 1.1, 50% below the median, 80% inside p10-p90. With `rank`, only the top-N names per day."""
    yy = y.loc[dates]
    m = yy.notna() & fc["mean"].loc[dates].notna()
    if rank is not None:
        m &= rank.loc[dates].rank(axis=1, ascending=False, method="first") <= top
    keep = m.stack()
    keep = keep[keep].index                   # stack() keeps NaN rows in pandas 3, so select explicitly
    v = lambda d: d.loc[dates].stack().reindex(keep)
    r, mean, p10, p50, p90 = v(yy), v(fc["mean"]), v(fc["p10"]), v(fc["p50"]), v(fc["p90"])
    return {"n": len(r), "realized/mean": r.mean() / mean.mean(), "realized/old point": r.mean() / v(fc["median_raw"]).mean(),
            "below p50": (r < p50).mean(), "inside p10-p90": ((r >= p10) & (r <= p90)).mean(),
            "below p10": (r < p10).mean(), "above p90": (r > p90).mean()}


def reliability(fc: dict[str, pd.DataFrame], y: pd.DataFrame, dates, bins: int = 10) -> pd.DataFrame:
    """Realized vs forecast mean range by forecast decile (pooled stock-days)."""
    m = y.loc[dates].notna() & fc["mean"].loc[dates].notna()
    f, r = fc["mean"].loc[dates].where(m).stack().dropna(), y.loc[dates].where(m).stack().dropna()
    f, r = f.reindex(r.index.intersection(f.index)), r.reindex(r.index.intersection(f.index))
    d = pd.qcut(f.rank(method="first"), bins, labels=False) + 1
    g = pd.DataFrame({"forecast": f, "realized": r, "decile": d}).groupby("decile").mean()
    g["ratio"] = g["realized"] / g["forecast"]
    return g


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

        # Calibration: the live model (HAR + earnings + flags) as a distribution, fitted 2012-19.
        dist = fit_dist(p, eligible, y, SPLIT, h, ex_f)
        fc = dist.forecast(p, eligible, ex_f)
        fc = {k: v.where(eligible) for k, v in fc.items()}
        print(f"  calibration (z quantiles p10/p50/p90 {dist.zq[0.1]:+.2f}/{dist.zq[0.5]:+.2f}/{dist.zq[0.9]:+.2f};"
              f" mean is {np.interp(float(fc['s'].loc[oos_dates].stack().median()), Z_GRID, dist.mean_factor):.2f}x the"
              f" old point forecast at the median uncertainty):")
        crow = {}
        for tag, dates in [("IS 2012-19", is_dates), ("OOS 2020+", oos_dates)]:
            crow[f"all stocks | {tag}"] = calibration(fc, y, dates)
            crow[f"top {top} | {tag}"] = calibration(fc, y, dates, rank=fc["median_raw"], top=top)
        print(pd.DataFrame(crow).T.to_string(formatters={
            "n": "{:,.0f}".format, "realized/mean": "{:.2f}".format, "realized/old point": "{:.2f}".format,
            **{c: "{:.0%}".format for c in ("below p50", "inside p10-p90", "below p10", "above p90")}}))
        rel = reliability(fc, y, oos_dates)
        print("  OOS realized vs forecast mean, by forecast decile: " + "  ".join(
            f"D{d} {r.forecast:.1%}->{r.realized:.1%}" for d, r in rel.iterrows()))
        rows2 = {"rank by old point (live)": evaluate(fc["median_raw"], y, top, oos_dates),
                 "rank by forecast mean": evaluate(fc["mean"], y, top, oos_dates),
                 "rank by p90 (upside tail)": evaluate(fc["p90"], y, top, oos_dates)}
        print("  ranking variants, OOS 2020+ (live list keeps the old ranking unless one wins clearly):")
        print("  " + fmt_table(pd.DataFrame(rows2).T, top).replace("\n", "\n  "))
    print("\nlift = how much bigger the top picks' range was than the average stock's over the same window.\n"
          "top_in_top10% = share of picks that landed in that window's top 10% of movers (random = 10%).\n"
          "realized/expected above the all-stocks figure = the base model underrates that group.\n"
          "calibration: realized/mean should be ~1.00; 'old point' is the exp(log forecast) the list showed before\n"
          "  Dec 15 (a median-type number, so realized/old point > 1 is expected); inside p10-p90 should be ~80%.\n"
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
    ap.add_argument("--watchlist", action="store_true",
                    help="also print the grouped watch view and write scout/plan-<date>.md (retired routine, Dec 15)")
    ap.add_argument("--stale-ok", action="store_true",
                    help="save the list even if Yahoo hasn't posted today's bar (e.g. today was a market holiday)")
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
    now_et = pd.Timestamp.now(tz="America/New_York").tz_localize(None)
    want = now_et.normalize() if now_et.hour * 60 + now_et.minute >= 16 * 60 + 30 else now_et.normalize() - pd.Timedelta(days=1)
    while want.weekday() >= 5:
        want -= pd.Timedelta(days=1)
    stale = last < want and not a.stale_ok
    if stale:
        print(f"\n[radar] STALE DATA: the latest bar is {last.date()}, but {want.date()}'s should exist by now. Yahoo usually\n"
              "        posts it by about 5:30 PM ET. Rerun later. Nothing will be saved or logged on this run.\n"
              "        (If that day was a market holiday, rerun with --stale-ok.)\n")
    end = last + pd.Timedelta(days=1)
    sessions = pd.bdate_range(last + pd.Timedelta(days=1), periods=max(HORIZONS))
    live_earn, tonight, window, up = {}, None, {}, None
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
    # Model adopted 2026-12-15 (FINDINGS, catalyst test H2): earnings split by timing (before open / after close /
    # mid-session, with mid-session filings also flagged on the filing day) plus each stock's own earnings history.
    F = hist_next = None
    if earn is not None:
        import catalyst_test as ct
        ev = ct.load_events(list(p["close"].columns), p["close"].index, verbose=False)
        F = ct.build_features(p, eligible, ev, pd.Series(dtype=object))
        hist_next = ct.next_report_history(ev, F)
    exp, dist = {}, {}
    for h in HORIZONS:
        y = forward_range(p["high"], p["low"], p["close"], h)
        if F is not None:
            # Fit on history, then fill tonight's row from Yahoo (EDGAR only knows a report once it's filed).
            m = ct.fit_model(p, eligible, y, end, h, ct.extras_for(F, p, h)[ct.MODELS[2]])
            ex = ct.live_extras(F, p, h, last, window[h], up["when"], hist_next)
            fc = ct.forecast(m, p, eligible, ex)
        else:
            ex = {k: p[k] for k in FLAGS}
            fc = fit_dist(p, eligible, y, end, h, ex).forecast(p, eligible, ex)
        dist[h] = {k: v.loc[last] for k, v in fc.items()}
        exp[h] = dist[h]["median_raw"]          # ranking key (median), as tested in catalyst_test.py
    rank_by = exp[a.horizon].dropna()
    s = rank_by.nlargest(a.top)

    def table(names) -> pd.DataFrame:
        names = list(names)
        pct = lambda h, k: (dist[h][k][names] * 100).round(1)
        out = pd.DataFrame({
            "expected_range": pct(1, "mean").astype(str) + "%",
            "range_80%": pct(1, "p10").astype(str) + "-" + pct(1, "p90").astype(str) + "%",
            "exp_5d": pct(5, "mean").astype(str) + "%",
            "5d_80%": pct(5, "p10").astype(str) + "-" + pct(5, "p90").astype(str) + "%",
            "exp_10d": pct(10, "mean").astype(str) + "%",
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
    if a.watchlist:
        print(f"\nWatch view for {session}: {len(trade)} independent ideas among the top {len(names)}"
              f" (grouped when 60-day market-adjusted return correlation >= 0.4 with every member; best non-earnings name shown per group):")
        cols = [c for c in ["group", "names_in_group", "expected_range", "range_80%", "exp_5d", "price", "ATR%", "today_move",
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
    saved = {"ticker": names, "group": groups.values, "exp_1d": exp[1][names].values, "exp_5d": exp[5][names].values,
             "exp_10d": exp[10][names].values,
             "reports_tonight": tonight[names].values if tonight is not None else ""}
    for h in HORIZONS:
        for k in ("mean", "p10", "p90"):
            saved[f"{k}_{h}d"] = dist[h][k][names].values
    if stale:
        print("[radar] stale data: list NOT saved, IV NOT logged. Rerun after Yahoo posts today's bar.")
    else:
        save_list(pd.DataFrame(saved), str(last.date()), "radar" if a.horizon == 1 else f"radar_{a.horizon}d")
        print(f"[radar] saved the top {len(names)} to tracker/radar_lists.csv (score them tomorrow: python radar_score.py)")
    if a.log_iv and not stale:
        from bread.iv import EARN_LOG_PATH, log_iv

        def iv_frame(names) -> pd.DataFrame:
            f = pd.DataFrame({
                "price": p["close"].loc[last, names], "exp_1d": exp[1][names], "exp_5d": exp[5][names],
                "exp_10d": exp[10][names], "mean_1d": dist[1]["mean"][names], "mean_5d": dist[5]["mean"][names],
                "mean_10d": dist[10]["mean"][names], "atr_pct": p["atr_pct"].loc[last, names],
                "reports_10d": window[10][names] if window else np.nan,
            }, index=names)
            if up is not None:
                f["next_earnings"] = up["next_earnings"].reindex(names)
                f["when"] = up["when"].reindex(names)
            return f

        names = exp[1].dropna().nlargest(a.log_iv).index
        print(f"\n[iv] fetching option chains for the top {len(names)} names (~1-2 min)...")
        log_iv(iv_frame(names), last)
        # Pre-earnings implied moves for names reporting within 10 sessions that aren't in the top N (Yahoo pool only).
        # Separate file, so the straddle test's population in iv_log.csv stays exactly as pre-registered.
        if window:
            soon = window[10][window[10]].index.intersection(exp[1].dropna().index).difference(names)
            extra = exp[1][soon].nlargest(a.log_iv).index
            if len(extra):
                print(f"[iv] also logging {len(extra)} names that report within 10 sessions (pre-earnings implied moves)...")
                log_iv(iv_frame(extra), last, path=EARN_LOG_PATH)
    ns = sessions[0]
    half = (ns.month, ns.day) in ((12, 24), (7, 3)) or (ns.month == 11 and ns.weekday() == 4 and 23 <= ns.day <= 29)
    if half:
        print(f"\n[holiday] {ns.date()} is a half day: ranges have run about 20% BELOW the forecast on half days "
              "(catalyst test, both universes). Shrink tomorrow's numbers accordingly.")
    elif ns.month == 12 and 26 <= ns.day <= 31:
        print(f"\n[holiday] {ns.date()} is in the Dec 26-31 stretch: ranges have run about 12-15% below the forecast "
              "(catalyst test, both universes).")
    print("\nexpected_range = tomorrow's AVERAGE high-low (incl. gap) for names like this; exp_5d / exp_10d = average high-low\n"
          "over the next 5 / 10 sessions. range_80% = 8 in 10 such names land inside it (1 in 10 above the top end):\n"
          "plan for the top end on a bad day, not the average. Until Dec 14 the list showed a median-type number about 10-15%\n"
          "lower. Since Dec 15 earnings nights also use report timing and each stock's own past earnings moves\n"
          "(FINDINGS 2026-12-15). radar_score.py tracks whether these numbers stay honest.\n"
          "The radar forecasts SIZE only, no direction (FINDINGS 2026-12-15). Since the Dec 15 pivot its job is collecting\n"
          "forecast-vs-implied-move data for the options pricing test: run it nightly with --log-iv 100.")


if __name__ == "__main__":
    main()
