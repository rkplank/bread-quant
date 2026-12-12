import numpy as np
import pandas as pd
import pytest

from bread import indicators as ind
from bread.backtest import Config, run_backtest
from tests.test_backtest import make, uptrend


def test_rsi_bounds_and_direction():
    up = pd.Series(np.arange(1, 60, dtype=float))
    down = up[::-1].reset_index(drop=True)
    assert ind.rsi(up, 14).iloc[-1] == pytest.approx(100.0)
    assert ind.rsi(down, 14).iloc[-1] < 1.0


def test_rsi_pullback_buys_dip_and_exits_on_bounce():
    s = list(uptrend(300))
    s += [s[-1] * 0.97, s[-1] * 0.94]          # two-day dip -> RSI(2) very low
    s += [s[-1] * 1.03 ** k for k in range(1, 15)]  # bounce
    prices = {"SPY": make(uptrend(len(s), 300, 0.0005)), "AAA": make(np.array(s))}
    cfg = Config(setup="rsi_pullback", rsi_len=2, rsi_entry=10, rsi_exit=70,
                 stop_atr=3, trail_atr=0, time_stop_days=10_000, max_hold=10)
    tr = run_backtest(prices, cfg).trades
    dip_trades = tr[tr.entry_date == prices["AAA"].index[301]]
    assert len(dip_trades) == 1
    t = dip_trades.iloc[0]
    assert t.reason == "exit_signal" and t.pnl > 0 and t.days <= 3


def test_ma_cross_requires_volume():
    s = list(uptrend(260, drift=0.001))
    s += [s[-1] * 0.995 ** k for k in range(1, 20)]   # dip so fast < slow
    s += [s[-1] * 1.01 ** k for k in range(1, 30)]    # recover -> cross up
    quiet = make(np.array(s), vol=10_000_000)
    prices = {"SPY": make(uptrend(len(s), 300, 0.0005)), "AAA": quiet}
    cfg = Config(setup="ma_cross", vol_mult=1.5, trend_sma=0)
    assert len(run_backtest(prices, cfg).trades) == 0     # flat volume never confirms
    cfg = Config(setup="ma_cross", vol_mult=0.5, trend_sma=0)
    assert len(run_backtest(prices, cfg).trades) >= 1
