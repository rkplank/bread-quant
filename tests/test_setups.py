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


def test_episodic_pivot_stop_entry_partial_and_ma_exit():
    n = 260
    close = [20.0 * (1.0005 ** i) for i in range(n)]
    df = make(np.array(close + [close[-1]] * 40))
    g = n                                               # gap day
    prev = df["Close"].iloc[g - 1]
    df.iloc[g, :4] = [prev * 1.10, prev * 1.16, prev * 1.09, prev * 1.15]   # O H L C: gap, strong close
    df.iloc[g, 4] = 50_000_000                          # 5x volume
    for k in range(1, 30):                              # steady run-up after the gap
        px = prev * 1.15 * (1.01 ** k)
        df.iloc[g + k, :4] = [px * 0.995, px * 1.01, px * 0.99, px]
    for k in range(30, 40):                             # then a drop that breaks the 10-day SMA
        px = prev * 1.15 * (1.01 ** 29) * (0.97 ** (k - 29))
        df.iloc[g + k, :4] = [px * 1.0, px * 1.01, px * 0.99, px]
    prices = {"SPY": make(uptrend(len(df), 300, 0.0005)), "AAA": df}
    cfg = Config(setup="episodic_pivot", entry_mode="stop_high", stop_mode="signal_low",
                 trend_sma=0, trail_atr=0, time_stop_days=10_000, exit_ma=10,
                 partial_days=3, partial_frac=0.33)
    tr = run_backtest(prices, cfg).trades
    assert len(tr) == 2
    part, rest = tr.iloc[0], tr.iloc[1]
    assert part.reason == "partial" and rest.reason == "exit_signal"
    assert part.entry_date == df.index[g + 1]
    assert part.entry == pytest.approx(max(df["Open"].iloc[g + 1], df["High"].iloc[g]) * 1.001)
    assert rest.pnl > 0 and rest.r_multiple > 1


def test_journal_r_multiples():
    from journal import report
    df = pd.DataFrame([
        dict(setup="a", shares=10, plan_entry=100, plan_stop=95, fill_in=100, fill_out=110, followed_plan="y"),
        dict(setup="a", shares=10, plan_entry=100, plan_stop=95, fill_in=101, fill_out=95, followed_plan="n"),
        dict(setup="b", shares=10, plan_entry=50, plan_stop=48, fill_in=50, fill_out=None, followed_plan="y"),
    ])
    out = report(df)
    assert "closed 2, open 1" in out and "Win rate 50%" in out and "+2.00" in out
