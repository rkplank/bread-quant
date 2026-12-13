import numpy as np
import pandas as pd
import pytest

from bread.orb import ORBConfig, simulate_day


def day(bars):
    idx = pd.date_range("2026-12-01 09:30", periods=len(bars), freq="5min", tz="America/New_York")
    return pd.DataFrame(bars, columns=["Open", "High", "Low", "Close", "Volume"], index=idx)


def test_long_breakout_held_to_close():
    d = day([[100, 101, 99.5, 100.8, 1e5], [100.8, 101.5, 100.7, 101.4, 1e5], [101.4, 103, 101.3, 102.9, 1e5]])
    t = simulate_day(d, atr=4.0, cfg=ORBConfig(slippage_bps=0))
    assert t["entry"] == 101 and t["exit"] == 102.9 and t["reason"] == "close"
    assert t["gross_R"] == pytest.approx(1.9 / 0.4)


def test_stop_on_entry_bar_is_conservative():
    d = day([[100, 101, 99.5, 100.8, 1e5], [100.8, 101.2, 100.0, 100.5, 1e5]])
    t = simulate_day(d, atr=4.0, cfg=ORBConfig(slippage_bps=0))
    assert t["reason"] == "stop" and t["gross_R"] == pytest.approx(-1.0)


def test_red_first_bar_skipped_when_long_only_and_costs_in_R():
    d = day([[100, 100.5, 99, 99.2, 1e5], [99.2, 99.3, 98, 98.1, 1e5]])
    assert simulate_day(d, 4.0, ORBConfig()) is None
    t = simulate_day(d, 4.0, ORBConfig(long_only=False, slippage_bps=5))
    assert t["side"] == -1 and t["cost_R"] == pytest.approx(2 * 0.0005 * 99 / 0.4)
