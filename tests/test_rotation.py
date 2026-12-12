import numpy as np
import pandas as pd

from bread.rotation import RotationConfig, run_rotation, target_weights
from tests.test_backtest import make


def trend(n, drift, start=100.0):
    return start * np.cumprod(np.full(n, 1 + drift))


def test_picks_strongest_uptrend_and_uses_cash_when_nothing_trends():
    n = 600
    prices = {
        "UP": make(trend(n, 0.002)), "MILD": make(trend(n, 0.0005)),
        "DOWN": make(trend(n, -0.001)), "BIL": make(trend(n, 0.0001)),
    }
    tw = target_weights(pd.DataFrame({t: d["Close"] for t, d in prices.items()}), RotationConfig(top_n=2))
    last = tw.iloc[-1]
    assert last["UP"] == 0.5 and last["MILD"] == 0.5 and last["DOWN"] == 0.0

    bear = {"A": make(trend(n, -0.001)), "B": make(trend(n, -0.002)), "BIL": make(trend(n, 0.0001))}
    tw = target_weights(pd.DataFrame({t: d["Close"] for t, d in bear.items()}), RotationConfig(top_n=2))
    assert tw.iloc[-1]["BIL"] == 1.0


def test_equity_tracks_held_asset():
    n = 600
    prices = {"UP": make(trend(n, 0.002)), "BIL": make(trend(n, 0.0))}
    eq, holdings, _ = run_rotation(prices, RotationConfig(top_n=1, cost_bps=0))
    # Fully invested in UP after the first rebalance: equity should grow ~0.2%/day.
    daily = eq.pct_change().dropna()
    assert abs(daily.iloc[-50:].mean() - 0.002) < 1e-4
