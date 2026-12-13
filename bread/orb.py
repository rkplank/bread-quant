"""Opening-range breakout (ORB) on "stocks in play", after Zarattini, Barbon & Aziz (2024).

A stock is "in play" when its first 5 minutes trade far more volume than usual
(relative volume, RVOL5). The first 5-minute candle sets the direction:
  green candle -> buy a break above its high;  red candle -> short a break below its low.
Stop: 10% of the 14-day ATR from the entry (paper's rule), or the other side of the 5-min bar.
Exit: stop, or the day's close. One trade per stock per day.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

FIRST5_SHARE = 0.06   # first 5 minutes typically trade ~6% of a day's volume; scales RVOL5


@dataclass
class ORBConfig:
    min_price: float = 5.0
    min_avg_volume: float = 1_000_000
    min_atr: float = 0.50
    min_rvol: float = 1.0          # first-5-min volume vs normal first-5-min volume
    top_n: int = 20                # trade the N highest-RVOL names each day
    stop_mode: str = "atr"         # "atr" (10% of ATR) or "bar" (other side of first 5-min bar)
    stop_atr_frac: float = 0.10
    long_only: bool = True
    slippage_bps: float = 5.0      # per side


def first_bar(day: pd.DataFrame) -> pd.Series | None:
    """The 9:30-9:35 bar of a regular-session 5-minute DataFrame."""
    if day.empty:
        return None
    b = day.iloc[0]
    if day.index[0].hour != 9 or day.index[0].minute != 30:
        return None
    return b


def rvol5(first_volume: float, avg_daily_volume: float) -> float:
    expected = avg_daily_volume * FIRST5_SHARE
    return first_volume / expected if expected > 0 else np.nan


def simulate_day(day: pd.DataFrame, atr: float, cfg: ORBConfig) -> dict | None:
    """Simulate one stock-day. Returns trade dict with gross and net R, or None if no trade."""
    b = first_bar(day)
    if b is None or b["Close"] == b["Open"]:
        return None
    side = 1 if b["Close"] > b["Open"] else -1
    if cfg.long_only and side < 0:
        return None
    level = b["High"] if side > 0 else b["Low"]
    if cfg.stop_mode == "bar":
        stop_dist = b["High"] - b["Low"]
    else:
        stop_dist = cfg.stop_atr_frac * atr
    if not np.isfinite(stop_dist) or stop_dist <= 0:
        return None

    rest = day.iloc[1:]
    hi, lo, op, cl = (rest[c].to_numpy() for c in ("High", "Low", "Open", "Close"))
    trig = hi > level if side > 0 else lo < level
    if not trig.any():
        return None
    e = int(trig.argmax())
    entry = level
    stop = entry - side * stop_dist
    hit = (lo[e:] <= stop) if side > 0 else (hi[e:] >= stop)
    if hit.any():   # includes the entry bar: conservative when both happen in one bar
        k = int(hit.argmax())
        gapped = (op[e + k] < stop) if side > 0 else (op[e + k] > stop)
        exit_px, reason = (op[e + k] if (gapped and k > 0) else stop), "stop"
    else:
        exit_px, reason = cl[-1], "close"
    gross_r = side * (exit_px - entry) / stop_dist
    cost_r = 2 * cfg.slippage_bps / 10_000 * entry / stop_dist
    gross_ret = side * (exit_px / entry - 1)
    return {"side": side, "entry": entry, "exit": exit_px, "stop_dist": stop_dist,
            "gross_R": gross_r, "net_R": gross_r - cost_r, "cost_R": cost_r,
            "gross_ret": gross_ret, "net_ret": gross_ret - 2 * cfg.slippage_bps / 10_000, "reason": reason}
