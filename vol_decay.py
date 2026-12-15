"""Volatility decay: after a shock, how fast does a stock's daily range fade back to normal?

The radar forecasts tomorrow's range and the 5/10-day window. A 2-10 day swing trade cares about the
SHAPE in between: if a crash-day name moves 3x its normal range on day 1 but 1.3x by day 4, a 10-day
stop sized off day 1's number is far too wide by day 4, and a trade that needs big moves runs out of
fuel. Earlier work (FINDINGS 2026-12-13, "move in progress") found shocked names' range runs 0.84-0.92x
what HAR implies, i.e. vol fades faster than the HAR inputs suggest. This measures the fade directly.

Event = a shock day (close-to-close move >= 2.5 ATR or volume >= 3x average; same rule as vol_radar.py)
with no other shock in the prior 10 sessions, on a liquid stock. Day 0 is the shock day.
Baseline b = the stock's average daily true range (% of price) over the 60 sessions BEFORE day 0.
For k = 1..K: ratio_k = true range on day k / b.

Model (one OLS per k, fitted 2012-19, judged 2020+):
    log(ratio_k) = a_k + b1_k * log(r1/b) + b5_k * log(r5/b) + b22_k * log(r22/b) + c_k * earnings + d_k * down
where r1, r5, r22 are day 0's 1/5/22-day average true range (% of price), earnings = a report on day 0 or
the night before (needs SEC_USER_AGENT), down = day 0 closed lower. b1_k shrinking with k IS the decay;
its half-life is reported. Forecasts are means (log errors smeared back, per k).

Out of sample it's scored against what you'd use otherwise, per day k and summed over days 1-10
(the total range a 10-day hold sees):
    decay model   this file
    flat HAR      the radar's 1-day forecast made on day 0, carried forward unchanged
    flat r22      day 0's 22-day average range (includes the shock)
    baseline      pre-shock normal range (assumes the shock is already over)
bias = mean realized / mean forecast (1.00 = honest); error = mean |log(realized / forecast)| (lower = better).

Usage:
    python vol_decay.py --test                     # decay curves + out-of-sample scoring
    python vol_decay.py --test --universe pit500   # same on point-in-time S&P 500
    python vol_decay.py --live                     # expected daily range path for names shocked in the last 5 sessions
    python vol_decay.py --live --tickers RH BHF    # just these names (if they had a shock in the last 5 sessions)
"""
from __future__ import annotations

import argparse
import os
import warnings

import numpy as np
import pandas as pd

from vol_radar import FLAGS, SPLIT, fit_dist, forward_range, panels, universe_for

warnings.filterwarnings("ignore", "divide by zero encountered in log", RuntimeWarning)  # zero-range days -> dropped

K = 15                 # days after the shock modelled (live paths need up to day 5 + 10)
COOLDOWN = 10          # an event needs no other shock in the prior COOLDOWN sessions
BASE_WIN = 60          # baseline window, sessions before day 0
X_COLS = ["x1", "x5", "x22", "earn", "down"]


def baseline(p: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Average daily true range (% of price) over the BASE_WIN sessions before each day (day itself excluded)."""
    return (p["tr"] / p["close"]).rolling(BASE_WIN, min_periods=40).mean().shift(1)


def shock_events(p: dict[str, pd.DataFrame], eligible: pd.DataFrame, cooldown: int = COOLDOWN) -> pd.DataFrame:
    shock = p["shock_d1"].fillna(False).astype(bool)
    prior = shock.astype(float).rolling(cooldown, min_periods=1).max().shift(1).fillna(0) > 0
    return shock & ~prior & eligible.fillna(False)


def event_table(p: dict[str, pd.DataFrame], events: pd.DataFrame, earn: pd.DataFrame | None = None,
                har_1d: pd.DataFrame | None = None, k_max: int = K) -> pd.DataFrame:
    """One row per event (date, ticker): day-0 features and realized ratio_k for k = 0..k_max."""
    b = baseline(p)
    r = p["tr"] / p["close"]
    ev = events & b.notna() & (b > 0)
    cols = {
        "b": b, "r0": r,
        "x1": np.log(r / b), "x5": np.log(p["r5"] / b), "x22": np.log(p["r22"] / b),
        "down": (p["close"] < p["close"].shift(1)).astype(float),
        "move_atr": p["move_atr"], "rvol": p["rvol"],
    }
    if earn is not None:
        e = earn.reindex_like(r).fillna(False).astype(float)
        cols["earn"] = np.maximum(e, e.shift(1).fillna(0))     # reported on day 0 or the night before
    else:
        cols["earn"] = r * 0.0
    if har_1d is not None:
        cols["har_1d"] = har_1d.reindex_like(r)
    for k in range(0, k_max + 1):
        cols[f"ratio_{k}"] = r.shift(-k) / b
    stacked = [c.where(ev).stack(future_stack=True).rename(name) for name, c in cols.items()]
    df = pd.concat(stacked, axis=1)
    df = df[df["x1"].notna()].replace([np.inf, -np.inf], np.nan)
    df.index.names = ["date", "ticker"]
    return df


def kind(df: pd.DataFrame, shock_atr: float = 2.5) -> pd.Series:
    big = df["move_atr"].abs() >= shock_atr
    out = np.where(df["earn"] > 0, "earnings", np.where(big & (df["move_atr"] < 0), "crash",
                   np.where(big, "surge", "volume only")))
    return pd.Series(out, index=df.index)


class DecayModel:
    def __init__(self, coefs: pd.DataFrame, smear: pd.Series):
        self.coefs, self.smear = coefs, smear      # coefs: index k, columns const + X_COLS

    def predict_ratio(self, df: pd.DataFrame, k: int) -> pd.Series:
        c = self.coefs.loc[k]
        z = c["const"] + sum(c[x] * df[x].fillna(0) for x in X_COLS)
        return np.exp(z) * self.smear.loc[k]

    def path(self, x: pd.Series, k_max: int = 10) -> pd.Series:
        """Expected range / baseline on days 1..k_max for an event with day-0 features x."""
        row = x.to_frame().T.astype(float)
        return pd.Series({k: float(self.predict_ratio(row, k).iloc[0]) for k in range(1, k_max + 1)})

    def half_life(self, x: pd.Series, k_max: int = 10) -> float:
        """Half-life (sessions) of the EXCESS range (range / baseline - 1) for an event with features x:
        fit excess_k = A * phi^k over the days where excess is still above 5%."""
        ex = self.path(x, k_max) - 1
        ex = ex[ex > 0.05]
        if len(ex) < 3:
            return float("nan")
        slope = np.polyfit(ex.index.to_numpy(dtype=float), np.log(ex.to_numpy()), 1)[0]
        return float(np.log(0.5) / slope) if slope < 0 else float("inf")


def fit_decay(df: pd.DataFrame, k_max: int = K) -> DecayModel:
    rows, smear = {}, {}
    for k in range(1, k_max + 1):
        y = np.log(df[f"ratio_{k}"])
        d = pd.concat([df[X_COLS], y.rename("y")], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
        X = np.column_stack([np.ones(len(d)), d[X_COLS].to_numpy()])
        beta, *_ = np.linalg.lstsq(X, d["y"].to_numpy(), rcond=None)
        e = d["y"].to_numpy() - X @ beta
        rows[k] = dict(zip(["const"] + X_COLS, beta))
        smear[k] = float(np.mean(np.exp(e)))           # Duan smearing: log-model median -> mean
    return DecayModel(pd.DataFrame(rows).T, pd.Series(smear))


def score_forecasts(df: pd.DataFrame, model: DecayModel, k_max: int = 10) -> pd.DataFrame:
    """Per k (and summed over 1..k_max): bias and log error of each forecast of day-k range."""
    rows, tot = {}, {m: [0.0, 0.0] for m in ("decay model", "flat HAR", "flat r22", "baseline")}
    real_sum = pd.Series(0.0, index=df.index)
    fc_sum = {m: pd.Series(0.0, index=df.index) for m in tot}
    ok_all = pd.Series(True, index=df.index)
    for k in range(1, k_max + 1):
        y = df[f"ratio_{k}"] * df["b"]
        f = {"decay model": model.predict_ratio(df, k) * df["b"],
             "flat HAR": df["har_1d"] if "har_1d" in df else pd.Series(np.nan, index=df.index),
             "flat r22": np.exp(df["x22"]) * df["b"],
             "baseline": df["b"]}
        ok = y.notna() & (y > 0) & pd.concat(f.values(), axis=1).notna().all(axis=1)
        ok_all &= ok
        row = {"n": int(ok.sum()), "realized/baseline": (y[ok] / df["b"][ok]).mean()}
        for m, fc in f.items():
            row[f"{m} bias"] = y[ok].mean() / fc[ok].mean()
            row[f"{m} err"] = np.abs(np.log(y[ok] / fc[ok])).mean()
            fc_sum[m] = fc_sum[m] + fc.fillna(0)
        real_sum = real_sum + y.fillna(0)
        rows[f"day {k}"] = row
    row = {"n": int(ok_all.sum()), "realized/baseline": (real_sum[ok_all] / (df["b"][ok_all] * k_max)).mean()}
    for m in tot:
        row[f"{m} bias"] = real_sum[ok_all].mean() / fc_sum[m][ok_all].mean()
        row[f"{m} err"] = np.abs(np.log(real_sum[ok_all] / fc_sum[m][ok_all])).mean()
    rows[f"sum 1-{k_max}"] = row
    return pd.DataFrame(rows).T


def curves(df: pd.DataFrame, k_max: int = 10) -> pd.DataFrame:
    """Median ratio_k (range / pre-shock baseline) by event kind, k = 0..k_max."""
    g = df.assign(kind=kind(df))
    cols = [f"ratio_{k}" for k in range(0, k_max + 1)]
    out = pd.concat([g.groupby("kind")[cols].median(), g[cols].median().to_frame("all events").T])
    out.columns = [f"d{k}" for k in range(0, k_max + 1)]
    out.insert(0, "events", list(g.groupby("kind").size()) + [len(g)])
    return out


def days_to_normal(ratios: pd.Series, level: float = 1.25) -> int | None:
    below = [k for k, v in ratios.items() if v <= level]
    return below[0] if below else None


def run_test(p, eligible, earn) -> None:
    ev = shock_events(p, eligible)
    # "Flat HAR" = the live radar's 1-day MEAN forecast (HAR + earnings + shock flags, fitted 2012-19), carried forward.
    y1 = forward_range(p["high"], p["low"], p["close"], 1).where(eligible)
    ex = {k: p[k] for k in FLAGS}
    if earn is not None:
        ex = {"earn": earn, **ex}
    har = fit_dist(p, eligible, y1, SPLIT, 1, ex).forecast(p, eligible, ex)["mean"]
    df = event_table(p, ev, earn, har)
    is_df = df[df.index.get_level_values("date") < SPLIT]
    oos_df = df[df.index.get_level_values("date") >= SPLIT]
    print(f"[decay] {len(is_df):,} shock events 2012-19, {len(oos_df):,} in 2020+ "
          f"(cooldown {COOLDOWN} sessions; earnings {'on' if earn is not None else 'OFF: set SEC_USER_AGENT'})")

    for tag, d in [("2012-19", is_df), ("2020+", oos_df)]:
        print(f"\nMedian daily range / pre-shock baseline, day 0 = shock day ({tag}):")
        print(curves(d).to_string(float_format=lambda x: f"{x:.2f}"))

    model = fit_decay(is_df)
    print("\nDecay model weights (fitted 2012-19). x1 = how big day 0's range was vs normal; its weight shrinking"
          " with k is the fade:")
    print(model.coefs.loc[1:10].to_string(float_format=lambda x: f"{x:+.2f}"))
    g = is_df.assign(kind=kind(is_df))
    print("Expected range / pre-shock normal by day, median event of each kind (model fitted 2012-19):")
    for name, x in [("all events", is_df[X_COLS].median())] + [(k, d[X_COLS].median()) for k, d in g.groupby("kind")]:
        path = model.path(x)
        print(f"  {name:12s} " + " ".join(f"d{k} {v:.2f}" for k, v in path.items())
              + f" | half-life of the excess {model.half_life(x):.1f} sessions,"
              f" within 1.25x of normal by day {days_to_normal(path) or '>10'}")

    print("\nOut of sample (2020+): forecasting each day's range after a shock")
    sc = score_forecasts(oos_df, model)
    fm = {c: ("{:,.0f}".format if c == "n" else "{:.2f}".format) for c in sc.columns}
    print(sc.to_string(formatters=fm))
    print("\nbias = realized / forecast (1.00 = honest; below 1 = forecast too high). err = mean |log(realized/forecast)|.\n"
          "If 'flat HAR' bias drifts below 1 as days pass, carrying the radar's day-1 number forward overstates later\n"
          "days: size day-5+ stops off the decay path, not the day-1 forecast. The decay model must beat flat HAR on\n"
          "err out of sample (especially the 'sum 1-10' row) to be worth using.")


def run_live(p, eligible, earn, tickers: list[str] | None) -> None:
    ev = shock_events(p, eligible)
    df = event_table(p, ev, earn)
    model = fit_decay(df.dropna(subset=[f"ratio_{K}"]))      # all completed history
    last = p["close"].index[-1]
    recent = p["close"].index[-6:]                          # shock day within the last 5 sessions (or today)
    live = df[df.index.get_level_values("date").isin(recent)]
    if tickers:
        live = live[live.index.get_level_values("ticker").isin([t.upper() for t in tickers])]
    if live.empty:
        print("[decay] no qualifying shocks in the last 5 sessions" + (f" for {', '.join(tickers)}" if tickers else ""))
        return
    print(f"Expected daily range after recent shocks (as of {last.date()}); typical half-life of the excess"
          f" {model.half_life(df[X_COLS].median()):.1f} sessions.\n"
          "Columns are the NEXT sessions' expected true range (% of price, mean). 'normal' = pre-shock 60-day average.")
    rows = []
    pos = {d: i for i, d in enumerate(p["close"].index)}
    for (d, t), r in live.iterrows():
        r = r.astype(float)
        j = pos[last] - pos[d]                              # sessions since the shock (0 = shock was today)
        nxt = {f"+{i}": float(model.predict_ratio(r.to_frame().T, j + i).iloc[0]) * r["b"]
               for i in range(1, 11) if j + i <= K}
        ratios = pd.Series({i: v / r["b"] for i, v in enumerate(nxt.values(), start=1)})
        rows.append({"ticker": t, "shock": str(d.date()), "type": kind(r.to_frame().T).iloc[0],
                     "day0 range": r["r0"], "normal": r["b"], "today": float((p["tr"] / p["close"]).at[last, t]),
                     **nxt, "<=1.25x normal in": days_to_normal(ratios)})
    out = pd.DataFrame(rows).set_index("ticker").sort_values("day0 range", ascending=False)
    pct = lambda x: "" if pd.isna(x) else f"{x:.1%}"
    fm = {c: pct for c in out.columns if c.startswith("+") or c in ("day0 range", "normal", "today")}
    pd.set_option("display.width", 250)
    print(out.to_string(formatters=fm, na_rep=""))
    print("\nThe path is conditioned on the shock day only; it ignores what happened since. Use it to size later days'\n"
          "stops and to judge whether a 10-day hold still has the range it needs. It says nothing about direction.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--tickers", nargs="*")
    ap.add_argument("--universe", choices=["current", "pit500", "pit1500"], default="current")
    ap.add_argument("--min-dollar-vol", type=float, default=20e6)
    ap.add_argument("--min-price", type=float, default=5.0)
    ap.add_argument("--no-earnings", action="store_true")
    a = ap.parse_args()
    if not (a.test or a.live):
        ap.error("pick --test or --live")

    from bread.data import load_prices
    from bread.universe import sp1500
    tickers, member_fn = universe_for(a.universe if a.test else "current", sp1500())
    p = panels(load_prices(tickers, start="2012-01-01"))
    eligible = (p["dollar_vol"] >= a.min_dollar_vol) & (p["close"] >= a.min_price)
    if member_fn is not None:
        eligible &= member_fn(p["close"].index, p["close"].columns)
    earn = None
    if os.environ.get("SEC_USER_AGENT") and not a.no_earnings:
        from bread.earnings import earnings_panel
        earn = earnings_panel(list(p["close"].columns), p["close"].index).reindex_like(p["close"]).fillna(False)
    if a.test:
        run_test(p, eligible, earn)
    if a.live:
        run_live(p, eligible, earn, a.tickers)


if __name__ == "__main__":
    main()
