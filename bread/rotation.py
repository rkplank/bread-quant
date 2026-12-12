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


def simulate_weights(prices: dict[str, pd.DataFrame], tw: pd.DataFrame,
                     cost_bps: float = 5.0, start_equity: float = 10_000.0):
    """Simulate target weights decided at a close (rows of tw) and traded at the next open.

    Returns (equity series, {execution date: weights} for each change in holdings).
    """
    close, opn = _panel(prices, "Close"), _panel(prices, "Open")
    tw = tw.reindex(columns=close.columns, fill_value=0.0)
    idx = close.index
    exec_day = {idx[idx.get_loc(d) + 1]: d for d in tw.index if idx.get_loc(d) + 1 < len(idx)}
    if not exec_day:
        raise ValueError("not enough history to compute any signal")
    days = idx[idx >= min(exec_day)]

    w = pd.Series(0.0, index=close.columns)
    equity, eq_rows, holdings = start_equity, [], {}
    for d in days:
        prev = idx[idx.get_loc(d) - 1]
        c0, o1, c1 = close.loc[prev], opn.loc[d], close.loc[d]
        if d in exec_day:
            new_w = tw.loc[exec_day[d]]
            # Overnight move on old weights, trade at the open, then intraday on new weights.
            equity *= 1 + (w * (o1 / c0 - 1)).fillna(0).sum()
            turnover = (new_w - w).abs().sum()
            equity *= 1 - turnover * cost_bps / 10_000
            equity *= 1 + (new_w * (c1 / o1 - 1)).fillna(0).sum()
            grown = new_w * (c1 / o1).fillna(1)
            if turnover > 0.02 or not holdings:
                holdings[d] = new_w[new_w > 0].round(3).to_dict()
        else:
            equity *= 1 + (w * (c1 / c0 - 1)).fillna(0).sum()
            grown = w * (c1 / c0).fillna(1)
        w = grown / grown.sum() if grown.sum() > 0 else grown
        eq_rows.append((d, equity))

    return pd.Series(dict(eq_rows), name="equity"), holdings


def run_rotation(prices: dict[str, pd.DataFrame], cfg: RotationConfig | None = None):
    cfg = cfg or RotationConfig()
    if cfg.cash not in prices:
        raise ValueError(f"cash ETF {cfg.cash} must be in prices")
    tw = target_weights(_panel(prices, "Close"), cfg)
    if tw.empty:
        raise ValueError("not enough history to compute any signal")
    eq, holdings = simulate_weights(prices, tw, cfg.cost_bps, cfg.start_equity)
    return eq, holdings, tw
