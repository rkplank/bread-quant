"""How much SENS should you hold? The math of concentration.

1. SENS's actual risk profile: volatility, worst days, drawdowns.
2. Kelly sizing: the mathematically optimal fraction for a given belief about SENS's return.
3. Simulated 5-year outcomes for different SENS weights (block bootstrap of real daily
   returns, so crashes and correlations come from history).

Run it twice: once with history as-is, once with YOUR belief plugged in:
    python concentration.py
    python concentration.py --sens-return 0.40      # "I think SENS averages 40%/yr from here"

The key idea is volatility drag. A stock with 100% annual volatility loses about 50%/yr
of compound growth to its own swings (drag = vol^2 / 2). Being right about the company and
still losing money is entirely possible when the position is too big.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from bread.data import load_prices


def stats(r: pd.Series) -> dict:
    eq = (1 + r).cumprod()
    years = len(r) / 252
    return {
        "ann_return_arith": r.mean() * 252,
        "ann_vol": r.std() * np.sqrt(252),
        "cagr": eq.iloc[-1] ** (1 / years) - 1,
        "max_dd": (eq / eq.cummax() - 1).min(),
        "worst_day": r.min(),
        "days_moving_10pct+": int((r.abs() >= 0.10).sum()),
        "off_high_now": eq.iloc[-1] / eq.max() - 1,
    }


def simulate(rets: pd.DataFrame, weights: dict[str, float], years: int, paths: int,
             block: int, rng: np.random.Generator) -> np.ndarray:
    """Block bootstrap with monthly rebalancing. Returns ending wealth multiples per path."""
    arr = rets[list(weights)].to_numpy()
    w = np.array(list(weights.values()))
    n_days = years * 252
    n_blocks = n_days // block + 1
    starts = rng.integers(0, len(arr) - block, size=(paths, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(paths, -1)[:, :n_days]
    hold = np.tile(w, (paths, 1))
    for d in range(n_days):
        hold *= 1 + arr[idx[:, d]]
        if d % 21 == 20:                          # rebalance monthly
            hold = hold.sum(axis=1, keepdims=True) * w
    return hold.sum(axis=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default="SENS")
    ap.add_argument("--core", default="QQQ", help="diversified holding to pair it with")
    ap.add_argument("--start", default="2016-01-01")
    ap.add_argument("--sens-return", type=float, default=None,
                    help="your expected annual (arithmetic) return for the stock, e.g. 0.40")
    ap.add_argument("--years", type=int, default=5)
    ap.add_argument("--paths", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    t, core = a.ticker.upper(), a.core.upper()

    px = load_prices([t, core], start=a.start)
    rets = pd.DataFrame({k: v["Close"].pct_change() for k, v in px.items()}).dropna()
    rets["CASH"] = 0.0

    print(f"=== 1. {t} vs {core}, {rets.index[0].date()} to {rets.index[-1].date()} (daily, split-adjusted) ===")
    print(pd.DataFrame({t: stats(rets[t]), core: stats(rets[core])}).T.to_string(
        formatters={c: "{:.1%}".format for c in ["ann_return_arith", "ann_vol", "cagr", "max_dd", "worst_day", "off_high_now"]}))

    vol = rets[t].std() * np.sqrt(252)
    hist_mu = rets[t].mean() * 252
    mu = a.sens_return if a.sens_return is not None else hist_mu
    if a.sens_return is not None:
        rets[t] = rets[t] + (a.sens_return - hist_mu) / 252   # shift the mean, keep the swings

    print(f"\n=== 2. Kelly sizing for {t} (assumed return {mu:.0%}/yr, volatility {vol:.0%}) ===")
    drag = vol ** 2 / 2
    kelly = mu / vol ** 2
    print(f"  Volatility drag: about {drag:.0%}/yr of compound growth lost to swings.")
    print(f"  Expected compound growth if held alone: {mu - drag:+.0%}/yr.")
    if kelly <= 0:
        print("  Full Kelly weight: 0%. At this assumed return, the math says hold none.")
    else:
        print(f"  Full Kelly weight: {kelly:.0%}  |  Half Kelly (what pros use): {kelly / 2:.0%}")
    print("  (Kelly here treats the stock on its own, ignoring the rest of the portfolio. Use it as a ceiling.)")
    print("  Above full Kelly, adding more of the stock LOWERS long-run growth even if your return estimate is right.")

    print(f"\n=== 3. Simulated {a.years}-year outcomes, {a.paths} paths, monthly rebalance ===")
    rng = np.random.default_rng(a.seed)
    mixes = {
        f"90% {t} / 10% cash": {t: 0.9, "CASH": 0.1},
        f"50% {t} / 50% {core}": {t: 0.5, core: 0.5},
        f"25% {t} / 75% {core}": {t: 0.25, core: 0.75},
        f"10% {t} / 90% {core}": {t: 0.10, core: 0.90},
        f"100% {core}": {core: 1.0},
    }
    rows = {}
    for name, w in mixes.items():
        end = simulate(rets, w, a.years, a.paths, block=21, rng=rng)
        rows[name] = {
            "median_x": np.median(end), "p10_x": np.percentile(end, 10), "p90_x": np.percentile(end, 90),
            "P(lose >50%)": (end < 0.5).mean(), "P(double+)": (end >= 2).mean(),
        }
    df = pd.DataFrame(rows).T
    print(df.to_string(formatters={
        "median_x": "{:.2f}x".format, "p10_x": "{:.2f}x".format, "p90_x": "{:.2f}x".format,
        "P(lose >50%)": "{:.0%}".format, "P(double+)": "{:.0%}".format}))
    print("\n  x = ending value per $1. p10 = a bad-luck outcome (1 in 10), p90 = a good-luck outcome.")
    if a.sens_return is None:
        print(f"  This uses {t}'s own history. Re-run with --sens-return <your belief> to test your thesis.")


if __name__ == "__main__":
    main()
