"""Indicator helpers. Every value on date t uses only data up to and including t's close."""
from __future__ import annotations

import pandas as pd


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [df["High"] - df["Low"], (df["High"] - prev_close).abs(), (df["Low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def momentum(close: pd.Series, lookback: int = 126, skip: int = 5) -> pd.Series:
    """Return over `lookback` days, ignoring the most recent `skip` days (reduces short-term reversal noise)."""
    return close.shift(skip) / close.shift(lookback) - 1


def prior_high(close: pd.Series, n: int = 20) -> pd.Series:
    """Highest close of the previous n days (excludes today), for breakout tests."""
    return close.shift(1).rolling(n, min_periods=n).max()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Wilder's RSI."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, min_periods=n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, min_periods=n, adjust=False).mean()
    rs = gain / loss.replace(0, float("nan"))
    return (100 - 100 / (1 + rs)).fillna(100.0).where(loss.notna())
