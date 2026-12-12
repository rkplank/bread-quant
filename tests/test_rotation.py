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


def test_synthetic_leverage_and_trend_filter():
    from run_trend_leverage import Rule, synthetic_leveraged, trend_weights
    from bread.rotation import simulate_weights
    q = make(np.concatenate([trend(300, 0.002), trend(200, -0.003, 100 * 1.002 ** 300)]))
    x2 = synthetic_leveraged(q, 2, fee=0.0)
    r1, r2 = q["Close"].pct_change().iloc[5], x2["Close"].pct_change().iloc[5]
    assert abs(r2 - 2 * r1) < 1e-9
    safe = synthetic_leveraged(make(np.full(500, 50.0)), 1, fee=0.0)
    tw = trend_weights(q["Close"], "X2", "SAFE", Rule(sma=100))
    eq, hold = simulate_weights({"X2": x2, "SAFE": safe}, tw, cost_bps=0)
    # It must exit to SAFE during the downtrend, so it ends far above buy & hold of X2.
    assert eq.iloc[-1] / eq.iloc[0] > x2["Close"].iloc[-1] / x2["Close"].iloc[100]
    assert list(hold.values())[-1] == {"SAFE": 1.0}
