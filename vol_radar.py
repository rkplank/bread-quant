"""Volatility radar: which stocks are likely to move the most tomorrow?

Direction is hard to predict; the SIZE of moves is not. Volatility clusters (big days follow
big days), and it spikes around catalysts. This ranks the S&P 1500 each evening by expected
next-day range using only information known at today's close:

  atr_pct      14-day ATR as % of price           (how much it normally moves)
  range_exp    today's range / ATR                (range expansion: something happened)
  rvol         today's volume / 20-day average    (attention)
  vol_regime   5-day vs 60-day volatility         (is volatility rising?)
  abs_move     |today's close-to-close move| / ATR

Two scores are tested against simply sorting by ATR%:
  - equal-weight average of the feature ranks (no fitting), and
  - a HAR model (the standard volatility forecast: recent 1/5/22-day ranges plus volume),
    fitted by OLS on 2012-2019 only and judged on 2020+.
The live list uses the HAR model.

Usage:
    python vol_radar.py --test          # does the ranking actually predict big movers?
    python vol_radar.py                 # tonight's list for tomorrow (run after the close)
    python vol_radar.py --top 30 --earnings   # also look up next earnings dates for the list
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from bread.data import load_prices
from bread.universe import sp1500

FEATURES = ["atr_pct", "range_exp", "rvol", "vol_regime", "abs_move"]
SPLIT = pd.Timestamp("2020-01-01")


def panels(prices: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    f = {k: pd.DataFrame({t: d[k] for t, d in prices.items()}).sort_index() for k in ("Open", "High", "Low", "Close", "Volume")}
    c, h, l, v = f["Close"], f["High"], f["Low"], f["Volume"]
    pc = c.shift(1)
    tr = np.maximum(h - l, np.maximum((h - pc).abs(), (l - pc).abs()))
    atr = tr.rolling(14, min_periods=14).mean()
    ret = c.pct_change()
    out = {
        "close": c, "tr": tr, "atr": atr,
        "atr_pct": atr / c,
        "range_exp": (h - l) / atr,
        "rvol": v / v.rolling(20, min_periods=20).mean().shift(1),
        "vol_regime": ret.rolling(5).std() / ret.rolling(60).std(),
        "abs_move": ret.abs() * c / atr,
        "dollar_vol": (c * v).rolling(20).mean(),
        # HAR-style inputs: average true range (% of price) over 1, 5 and 22 days.
        "r1": tr / c,
        "r5": (tr / c).rolling(5).mean(),
        "r22": (tr / c).rolling(22).mean(),
    }
    # Target: tomorrow's true range as % of today's close (what a trader feels).
    out["next_range_pct"] = tr.shift(-1) / c
    return out


def score(p: dict[str, pd.DataFrame], eligible: pd.DataFrame) -> pd.DataFrame:
    ranks = [p[k].where(eligible).rank(axis=1, pct=True) for k in FEATURES]
    return sum(ranks) / len(ranks)


HAR_FEATURES = ["r1", "r5", "r22", "rvol", "vol_regime"]


def fit_har(p: dict[str, pd.DataFrame], eligible: pd.DataFrame, end: pd.Timestamp, n: int = 400_000,
            seed: int = 0, earn: pd.DataFrame | None = None) -> np.ndarray:
    """OLS of log(next-day range) on log features (+ an earnings-tonight dummy), data before `end` only."""
    cut = end - pd.Timedelta(days=1)
    # Zero ranges (High == Low) are dropped, not logged, so no -inf enters the regression.
    cols = [np.log(p[k].where(eligible & (p[k] > 0)).loc[:cut].stack()) for k in HAR_FEATURES]
    keys = list(HAR_FEATURES)
    if earn is not None:
        cols.append(earn.reindex_like(p["close"]).fillna(False).astype(float).where(eligible).loc[:cut].stack())
        keys.append("earn")
    y = np.log(p["next_range_pct"].where(eligible & (p["next_range_pct"] > 0)).loc[:cut].stack())
    df = pd.concat(cols + [y], axis=1, keys=keys + ["y"]).replace([np.inf, -np.inf], np.nan).dropna()
    if len(df) > n:
        df = df.sample(n, random_state=seed)
    X = np.column_stack([np.ones(len(df)), df[keys].to_numpy()])
    beta, *_ = np.linalg.lstsq(X, df["y"].to_numpy(), rcond=None)
    return beta


def har_score(p: dict[str, pd.DataFrame], eligible: pd.DataFrame, beta: np.ndarray,
              earn: pd.DataFrame | None = None) -> pd.DataFrame:
    out = beta[0]
    for b, k in zip(beta[1:], HAR_FEATURES):
        out = out + b * np.log(p[k].where(eligible).clip(lower=1e-6))
    if earn is not None and len(beta) > len(HAR_FEATURES) + 1:
        out = out + beta[-1] * earn.reindex_like(p["close"]).fillna(False).astype(float)
    return out


def evaluate(sc: pd.DataFrame, target: pd.DataFrame, top: int, mask_dates) -> dict:
    sc, target = sc.loc[mask_dates], target.loc[mask_dates]
    ic = sc.rank(axis=1).corrwith(target.rank(axis=1), axis=1, method="pearson").dropna()
    top_mean, all_mean, hit = [], [], []
    for d in sc.index:
        s, y = sc.loc[d].dropna(), target.loc[d].dropna()
        common = s.index.intersection(y.index)
        if len(common) < 200:
            continue
        s, y = s[common], y[common]
        picks = s.nlargest(top).index
        top_mean.append(y[picks].mean())
        all_mean.append(y.mean())
        hit.append((y[picks] >= y.quantile(0.9)).mean())
    return {
        "days": len(top_mean), "rank_corr (IC)": ic.mean(),
        f"top{top}_next_range": np.mean(top_mean), "avg_stock_next_range": np.mean(all_mean),
        "lift": np.mean(top_mean) / np.mean(all_mean),
        f"top{top}_in_top10%": np.mean(hit),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--min-dollar-vol", type=float, default=20e6)
    ap.add_argument("--min-price", type=float, default=5.0)
    ap.add_argument("--earnings", action="store_true", help="look up next earnings dates (slower)")
    ap.add_argument("--with-earnings", action="store_true",
                    help="(default when SEC_USER_AGENT is set) add 'reports tonight' as a model feature")
    ap.add_argument("--no-earnings", action="store_true", help="skip the earnings feature (faster, weaker)")
    a = ap.parse_args()
    if a.no_earnings:
        a.with_earnings = False
    elif os.environ.get("SEC_USER_AGENT"):
        a.with_earnings = True       # HAR + earnings won out of sample (lift 2.62x vs 2.35x), so it's the default
    elif not a.with_earnings:
        print("[radar] SEC_USER_AGENT not set: running without the earnings feature (weaker). See README.")

    prices = load_prices(sp1500(), start="2012-01-01")
    p = panels(prices)
    eligible = (p["dollar_vol"] >= a.min_dollar_vol) & (p["close"] >= a.min_price)
    sc = score(p, eligible)
    beta = fit_har(p, eligible, SPLIT)                      # fitted on 2012-2019 only
    har = har_score(p, eligible, beta)
    earn = None
    if a.with_earnings:
        from bread.earnings import earnings_panel
        earn = earnings_panel(list(p["close"].columns), p["close"].index)

    if a.test:
        print("HAR model weights (fitted on 2012-2019): " + ", ".join(
            f"{k} {b:+.2f}" for k, b in zip(["const"] + HAR_FEATURES, beta)))
        y = p["next_range_pct"].where(eligible)
        rows = {}
        models = [("HAR model", har)]
        if earn is not None:
            beta_e = fit_har(p, eligible, SPLIT, earn=earn)
            print("HAR + earnings weights: " + ", ".join(
                f"{k} {b:+.2f}" for k, b in zip(["const"] + HAR_FEATURES + ["earn"], beta_e)))
            print(f"  (earn {beta_e[-1]:+.2f} in log terms = reporting nights move about {np.exp(beta_e[-1]):.1f}x more)")
            models.append(("HAR + earnings", har_score(p, eligible, beta_e, earn)))
        models += [("equal-weight ranks", sc), ("ATR% alone", p["atr_pct"].where(eligible))]
        for name, s in models:
            for tag, dates in [("IS 2012-19", sc.index[(sc.index < SPLIT)][300:]), ("OOS 2020+", sc.index[sc.index >= SPLIT][:-1])]:
                rows[f"{name} | {tag}"] = evaluate(s, y, a.top, dates)
        df = pd.DataFrame(rows).T
        print(df.to_string(formatters={
            "rank_corr (IC)": "{:.2f}".format, f"top{a.top}_next_range": "{:.1%}".format,
            "avg_stock_next_range": "{:.1%}".format, "lift": "{:.2f}x".format,
            f"top{a.top}_in_top10%": "{:.0%}".format, "days": "{:.0f}".format}))
        print("\nlift = how much bigger the top picks' next-day range was than the average stock's.\n"
              "top_in_top10% = share of picks that landed in the day's top 10% of movers (random = 10%).\n"
              "The radar must beat 'ATR% alone' to be worth more than a simple volatility sort.")
        return

    # Live list uses the HAR model refitted on all history.
    end = har.index[-1] + pd.Timedelta(days=1)
    last = har.index[-1]
    tonight = None
    if earn is not None:
        from bread.earnings import reports_tonight, upcoming_earnings
        beta_e = fit_har(p, eligible, end, earn=earn)
        base = har_score(p, eligible, beta_e[:-1])
        pool = base.loc[last].dropna().nlargest(200).index      # Yahoo lookups only for the top 200
        up = upcoming_earnings(list(pool), last)
        nxt = pd.bdate_range(last + pd.Timedelta(days=1), periods=1)[0]
        tonight = reports_tonight(up, last, nxt).reindex(p["close"].columns).fillna(False)
        live = base.loc[last] + beta_e[-1] * tonight.astype(float)
    else:
        live = har_score(p, eligible, fit_har(p, eligible, end)).loc[last]
    s = np.exp(live.dropna()).nlargest(a.top)
    out = pd.DataFrame({
        "expected_range": (s * 100).round(1).astype(str) + "%",
        "price": p["close"].loc[last, s.index].round(2),
        "ATR%": (p["atr_pct"].loc[last, s.index] * 100).round(1),
        "today_range/ATR": p["range_exp"].loc[last, s.index].round(1),
        "rvol": p["rvol"].loc[last, s.index].round(1),
        "today_move": (p["close"].loc[last, s.index] / p["close"].shift(1).loc[last, s.index] - 1).map("{:+.1%}".format),
    })
    if tonight is not None:
        out["reports_tonight"] = tonight[s.index].map({True: "YES", False: ""})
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
    pd.set_option("display.width", 200)
    print(f"Volatility radar for the session after {last.date()} (top {a.top} expected movers):")
    print(out.to_string())
    print("\nThese are expected to MOVE, not to go up. Direction and timing come from the morning plan:"
          " in_play.py at 9:36, then your chart (VWAP, opening range, EMAs) and a plan card.")


if __name__ == "__main__":
    main()
