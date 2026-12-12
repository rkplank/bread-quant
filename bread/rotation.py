"""ETF momentum rotation (for the Roth).

Each rebalance day (last trading day of the month by default), at the close:
  1. Score every ETF by the average of its 1, 3, 6 and 12-month returns.
  2. Keep only ETFs that are above their 200-day SMA AND whose score beats cash
     (absolute momentum: if nothing is trending up, sit in cash).
  3. Hold the top N equally weighted. Empty slots go to the cash ETF.
Trades happen at the next day's open. Costs are charged on turnover.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

LOOKBACK_DAYS = {1: 21, 3: 63, 6: 126, 12: 252}


@dataclass
class RotationConfig:
    top_n: int = 2
    lookback_months: tuple[int, ...] = (1, 3, 6, 12)
    trend_sma: int = 200
    cash: str = "BIL"
    rebalance: str = "M"          # "M" monthly, "W" weekly
    cost_bps: float = 5.0         # per unit of turnover
    start_equity: float = 10_000.0


def _panel(prices: dict[str, pd.DataFrame], field: str) -> pd.DataFrame:
    return pd.DataFrame({t: df[field] for t, df in prices.items()}).sort_index()


def scores(close: pd.DataFrame, cfg: RotationConfig) -> pd.DataFrame:
    parts = [close / close.shift(LOOKBACK_DAYS[m]) - 1 for m in cfg.lookback_months]
    return sum(parts) / len(parts)


def target_weights(close: pd.DataFrame, cfg: RotationConfig) -> pd.DataFrame:
    """Weights decided at each rebalance close (rows only on rebalance days)."""
    sc = scores(close, cfg)
    sma = close.rolling(cfg.trend_sma, min_periods=cfg.trend_sma).mean()
    period = close.index.to_period(cfg.rebalance)
    reb_days = close.index[pd.Series(period, index=close.index) != pd.Series(period, index=close.index).shift(-1)]
    reb_days = reb_days[reb_days != close.index[-1]] if len(reb_days) else reb_days

    rows = {}
    risky = [c for c in close.columns if c != cfg.cash]
    for d in reb_days:
        s = sc.loc[d, risky].dropna()
        if s.empty:
            continue
        cash_score = sc.at[d, cfg.cash] if cfg.cash in sc and np.isfinite(sc.at[d, cfg.cash]) else 0.0
        ok = s[(close.loc[d, s.index] > sma.loc[d, s.index]) & (s > cash_score)]
        picks = ok.sort_values(ascending=False).index[: cfg.top_n]
        w = pd.Series(0.0, index=close.columns)
        w[list(picks)] = 1.0 / cfg.top_n
        w[cfg.cash] += 1.0 - w.sum()
        rows[d] = w
    return pd.DataFrame(rows).T


def run_rotation(prices: dict[str, pd.DataFrame], cfg: RotationConfig | None = None):
    cfg = cfg or RotationConfig()
    if cfg.cash not in prices:
        raise ValueError(f"cash ETF {cfg.cash} must be in prices")
    close, opn = _panel(prices, "Close"), _panel(prices, "Open")
    tw = target_weights(close, cfg)
    if tw.empty:
        raise ValueError("not enough history to compute any signal")

    idx = close.index
    exec_day = {idx[idx.get_loc(d) + 1]: d for d in tw.index}  # trade next open
    first = min(exec_day)
    days = idx[idx >= first]

    w = pd.Series(0.0, index=close.columns)
    equity, eq_rows, holdings = cfg.start_equity, [], {}
    for i, d in enumerate(days):
        prev = idx[idx.get_loc(d) - 1]
        c0, o1, c1 = close.loc[prev], opn.loc[d], close.loc[d]
        if d in exec_day:
            new_w = tw.loc[exec_day[d]]
            # Overnight move on old weights, then trade at the open, then intraday on new weights.
            r_night = (w * (o1 / c0 - 1)).fillna(0).sum()
            equity *= 1 + r_night
            turnover = (new_w - w).abs().sum()
            equity *= 1 - turnover * cfg.cost_bps / 10_000
            r_day = (new_w * (c1 / o1 - 1)).fillna(0).sum()
            equity *= 1 + r_day
            # Drift weights to the close.
            grown = new_w * (c1 / o1).fillna(1)
            w = grown / grown.sum() if grown.sum() > 0 else new_w
            holdings[d] = new_w[new_w > 0].round(3).to_dict()
        else:
            r = (w * (c1 / c0 - 1)).fillna(0).sum()
            equity *= 1 + r
            grown = w * (c1 / c0).fillna(1)
            w = grown / grown.sum() if grown.sum() > 0 else w
        eq_rows.append((d, equity))

    eq = pd.Series(dict(eq_rows), name="equity")
    return eq, holdings, tw
