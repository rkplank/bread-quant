"""LightGBM challenger to the radar's HAR model: does a tree model rank tomorrow's (and the next
5 / 10 days') biggest movers better than the HAR regression?

Same rules as vol_radar.py --test: features known at today's close, fitted on 2012-2019 only,
judged on 2020+, top-25 lift vs ATR% alone. The tree model gets the HAR inputs plus things a linear
log model can't use well (price level, dollar volume, today's range expansion and move, market-wide
volatility, interactions). Four settings are tried; the one picked for the verdict is chosen on
2018-19 after fitting on 2012-17, so the 2020+ period is never used to choose.

Overfitting checks (bread/overfit.py), on days spaced one horizon apart so windows don't overlap:
  - Deflated Sharpe of the daily log(top-25 range, LightGBM / HAR): is "beats HAR" real after
    trying four settings? Below 0.95 = not proven.
  - PBO across the four settings + HAR (performance = daily log lift over ATR%): above ~0.5 means
    picking the best-looking setting is no better than picking at random.

Usage:
    pip install lightgbm
    python radar_ml.py                       # all horizons, today's S&P 1500 (~10-20 min)
    python radar_ml.py --universe pit500     # point-in-time S&P 500 (survivorship fix)
    python radar_ml.py --horizons 1 --quick  # faster: next day only, two settings
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from bread.data import load_prices
from bread.overfit import deflated_sharpe, pbo, sharpe
from bread.universe import sp1500
from vol_radar import (HORIZONS, SPLIT, evaluate, fit, fmt_table, forward_any, forward_range, panels,
                       predict, universe_for, coverage_report)

LOG_FEATS = ["r1", "r5", "r22", "rvol", "vol_regime", "atr_pct", "range_exp", "abs_move", "dollar_vol", "close"]
FLAG_FEATS = ["shock_d1", "shock_d23"]
VALID_START = pd.Timestamp("2018-01-01")
CONFIGS = {
    "lgb small": dict(num_leaves=15, min_child_samples=500),
    "lgb big": dict(num_leaves=63, min_child_samples=500),
    "lgb small, regularized": dict(num_leaves=15, min_child_samples=2000, colsample_bytree=0.6, reg_lambda=5.0),
    "lgb big, regularized": dict(num_leaves=63, min_child_samples=2000, colsample_bytree=0.6, reg_lambda=5.0),
}


def feature_cube(p, earn_h: pd.DataFrame | None) -> tuple[list[str], list[np.ndarray]]:
    names, arrs = [], []
    for k in LOG_FEATS:
        names.append(k)
        arrs.append(np.log(p[k].clip(lower=1e-6)).to_numpy(np.float32))
    # market-wide volatility that day (median 5-day range across stocks), same for every stock
    mkt = np.log(p["r5"].median(axis=1).clip(lower=1e-6)).to_numpy(np.float32)
    names.append("mkt_r5")
    arrs.append(np.broadcast_to(mkt[:, None], p["r5"].shape))
    names.append("move_atr")
    arrs.append(p["move_atr"].to_numpy(np.float32))
    for k in FLAG_FEATS:
        names.append(k)
        arrs.append(p[k].to_numpy(np.float32))
    if earn_h is not None:
        names.append("earn")
        arrs.append(earn_h.reindex_like(p["close"]).fillna(False).to_numpy(np.float32))
    return names, arrs


def rows(mask: np.ndarray, arrs: list[np.ndarray]) -> np.ndarray:
    return np.column_stack([a[mask] for a in arrs])


def train(cfg: dict, X: np.ndarray, y: np.ndarray, seed: int = 0):
    import lightgbm as lgb

    params = {"objective": "regression", "learning_rate": 0.05, "bagging_fraction": 0.7, "bagging_freq": 1,
              "feature_fraction": 0.8, "seed": seed, "verbose": -1, "num_threads": 0}
    params.update({{"colsample_bytree": "feature_fraction", "min_child_samples": "min_data_in_leaf",
                    "reg_lambda": "lambda_l2"}.get(k, k): v for k, v in cfg.items()})
    return lgb.train(params, lgb.Dataset(X, y), num_boost_round=300)


def to_panel(model, pred_mask: np.ndarray, arrs, like: pd.DataFrame) -> pd.DataFrame:
    out = np.full(like.shape, np.nan, dtype=float)
    out[pred_mask] = model.predict(rows(pred_mask, arrs))
    return pd.DataFrame(out, index=like.index, columns=like.columns)


def daily_top(sc: pd.DataFrame, y: pd.DataFrame, top: int, dates) -> pd.Series:
    sc, y = sc.loc[dates], y.loc[dates]
    m = sc.notna() & y.notna()
    keep = m.sum(axis=1) >= 200
    sc, y = sc.where(m)[keep], y.where(m)[keep]
    pick = sc.rank(axis=1, ascending=False, method="first") <= top
    return y.where(pick).mean(axis=1)


def sample_mask(base: np.ndarray, n: int, seed: int) -> np.ndarray:
    idx = np.flatnonzero(base)
    if len(idx) > n:
        idx = np.random.default_rng(seed).choice(idx, n, replace=False)
    out = np.zeros(base.size, dtype=bool)
    out[idx] = True
    return out.reshape(base.shape)


def run(p, eligible, earn, top: int, horizons, configs: dict, n_train: int) -> None:
    dates = p["close"].index
    elig = eligible.to_numpy()
    for h in horizons:
        y = forward_range(p["high"], p["low"], p["close"], h).where(eligible)
        ylog = np.log(y.where(y > 0)).to_numpy()
        earn_h = forward_any(earn, h) if earn is not None else None
        names, arrs = feature_cube(p, earn_h)
        finite = np.isfinite(ylog) & elig
        for a in arrs:
            finite &= np.isfinite(a)
        pos = np.arange(len(dates))[:, None]

        def before(t):  # rows whose whole target window ends before t
            i = dates.searchsorted(t) - h - 1
            return pos <= i

        pred_mask = elig.copy()
        for a in arrs:
            pred_mask &= np.isfinite(a)

        # 1) choose a setting: fit on 2012-17, score on 2018-19
        tr = sample_mask(finite & before(VALID_START), n_train, 0)
        val_dates = dates[(dates >= VALID_START) & (dates < SPLIT)][:-h]
        val = {}
        for name, cfg in configs.items():
            m = train(cfg, rows(tr, arrs), ylog[tr])
            val[name] = evaluate(to_panel(m, pred_mask, arrs, y), y, top, val_dates)["lift"]
        chosen = max(val, key=val.get)

        # 2) refit every setting on 2012-19, judge on 2020+
        tr = sample_mask(finite & before(SPLIT), n_train, 1)
        oos_dates = dates[dates >= SPLIT][:-h]
        is_dates = dates[dates < SPLIT][300:]
        preds, imp = {}, None
        for name, cfg in configs.items():
            m = train(cfg, rows(tr, arrs), ylog[tr])
            preds[name] = to_panel(m, pred_mask, arrs, y)
            if name == chosen:
                imp = pd.Series(m.feature_importance("gain"), index=names)
        ex = {"earn": earn_h} if earn_h is not None else None
        b, _ = fit(p, eligible, y, SPLIT, h, ex)
        har_name = "HAR + earnings" if ex else "HAR"
        preds[har_name] = predict(p, eligible, b, ex)
        preds["ATR% alone"] = p["atr_pct"].where(eligible)

        print(f"\n=== {h}-day range: LightGBM vs HAR (fit 2012-19, judge 2020+) ===")
        print("settings scored on 2018-19 after fitting 2012-17 (lift): " +
              ", ".join(f"{k} {v:.2f}x" for k, v in val.items()) + f"  -> chosen: {chosen}")
        tab = {}
        for name in [chosen, har_name, "ATR% alone"] + [k for k in configs if k != chosen]:
            for tag, dd in [("IS 2012-19", is_dates), ("OOS 2020+", oos_dates)]:
                tab[f"{name}{' (chosen)' if name == chosen else ''} | {tag}"] = evaluate(preds[name], y, top, dd)
        print(fmt_table(pd.DataFrame(tab).T, top))

        step = oos_dates[::h]                                   # non-overlapping windows
        tops = {k: daily_top(v, y, top, step) for k, v in preds.items()}
        vs_har = {k: np.log(tops[k] / tops[har_name]).dropna() for k in configs}
        d = vs_har[chosen]
        dsr = deflated_sharpe(d.to_numpy(), n_trials=len(configs), trial_sharpes=[sharpe(v) for v in vs_har.values()])
        print(f"OOS, {len(d)} non-overlapping days: chosen LightGBM's top-{top} range is "
              f"{np.exp(d.mean()) - 1:+.1%} vs HAR's on average, better on {np.mean(d > 0):.0%} of days; "
              f"Deflated Sharpe {dsr:.2f} ({'passes' if dsr >= 0.95 else 'NOT proven'})")
        perf = pd.DataFrame({k: np.log(tops[k] / tops["ATR% alone"]) for k in list(configs) + [har_name]}).dropna()
        print(f"PBO across the {perf.shape[1]} models (lift over ATR%): {pbo(perf):.2f} (above ~0.5 = choosing is luck)")
        if imp is not None:
            imp = (imp / imp.sum()).sort_values(ascending=False)
            print("chosen model's feature importance (share of gain): " +
                  ", ".join(f"{k} {v:.0%}" for k, v in imp.head(8).items()))
    print("\nTo replace HAR in the live list, LightGBM must beat it OOS at every horizon, with Deflated Sharpe >= 0.95"
          " and PBO below 0.5. Otherwise HAR stays: simpler and nearly as good.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", choices=["current", "pit500", "pit1500"], default="current")
    ap.add_argument("--horizons", type=int, nargs="+", choices=HORIZONS, default=list(HORIZONS))
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--quick", action="store_true", help="two settings and a smaller training sample")
    ap.add_argument("--n-train", type=int, default=600_000)
    ap.add_argument("--min-dollar-vol", type=float, default=20e6)
    ap.add_argument("--min-price", type=float, default=5.0)
    ap.add_argument("--no-earnings", action="store_true")
    a = ap.parse_args()
    try:
        import lightgbm  # noqa: F401
    except ImportError:
        raise SystemExit("LightGBM isn't installed: pip install lightgbm")
    configs = dict(list(CONFIGS.items())[::3]) if a.quick else CONFIGS
    n_train = min(a.n_train, 250_000) if a.quick else a.n_train

    tickers, member_fn = universe_for(a.universe, sp1500())
    p = panels(load_prices(tickers, start="2012-01-01"))
    eligible = (p["dollar_vol"] >= a.min_dollar_vol) & (p["close"] >= a.min_price)
    if member_fn is not None:
        member = member_fn(p["close"].index, p["close"].columns)
        coverage_report(member, p["close"])
        eligible &= member
    earn = None
    if not a.no_earnings and os.environ.get("SEC_USER_AGENT"):
        from bread.earnings import earnings_panel
        earn = earnings_panel(list(p["close"].columns), p["close"].index).reindex_like(p["close"]).fillna(False)
    elif not a.no_earnings:
        print("[ml] SEC_USER_AGENT not set: running without earnings (both models lose it)")
    print(f"[ml] universe {a.universe}, horizons {a.horizons}, {len(configs)} LightGBM settings, "
          f"{n_train:,} training rows")
    run(p, eligible, earn, a.top, a.horizons, configs, n_train)


if __name__ == "__main__":
    main()
