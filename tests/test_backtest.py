"""Sanity tests on synthetic prices (no network). These check mechanics, not profitability."""
import numpy as np
import pandas as pd
import pytest

from bread.backtest import Config, metrics, run_backtest
from score_picks import score


def make(closes, start="2020-01-01", vol=10_000_000):
    idx = pd.bdate_range(start, periods=len(closes))
    c = pd.Series(closes, index=idx, dtype=float)
    o = c.shift(1).fillna(c.iloc[0])
    return pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.005,
                         "Low": np.minimum(o, c) * 0.995, "Close": c, "Volume": vol})


def uptrend(n=400, start=20.0, drift=0.002):
    return start * np.cumprod(np.full(n, 1 + drift))


def base_prices(stock):
    return {"SPY": make(uptrend(len(stock), 300, 0.0005)), "AAA": make(stock)}


def test_enters_next_open_and_respects_caps():
    res = run_backtest(base_prices(uptrend()), Config(start_equity=10_000))
    tr = res.trades
    assert len(tr) >= 1
    first = tr.iloc[0]
    df = make(uptrend())
    # Entry happens on a day after a signal, at that day's open plus slippage.
    assert first.entry == pytest.approx(df.at[first.entry_date, "Open"] * 1.001)
    assert first.shares * first.entry <= 10_000 * 0.30 + 1e-6


def test_gap_down_fills_at_open_not_stop():
    s = list(uptrend(300))
    crash = s[-1] * 0.5
    s += [crash] * 30
    prices = base_prices(np.array(s))
    df = prices["AAA"]
    df.iloc[300, df.columns.get_loc("Open")] = crash   # gap opens at the crash price
    df.iloc[300, df.columns.get_loc("Low")] = crash * 0.995
    tr = run_backtest(prices, Config(time_stop_days=1000)).trades
    gap = tr[tr.reason == "stop_gap"]
    assert len(gap) == 1
    assert gap.iloc[0].exit == pytest.approx(crash * 0.999)


def test_time_stop_exits_flat_trades():
    n = 300
    aaa = list(uptrend(260))
    aaa.append(aaa[-1] * 1.03)                  # day 260: breakout bar
    aaa += [aaa[-1]] * (n - len(aaa))           # then goes nowhere
    spy = [300.0] * 260 + [315.0] * (n - 260)   # market filter only turns on at day 260
    prices = {"SPY": make(spy), "AAA": make(aaa)}
    tr = run_backtest(prices, Config(time_stop_days=10)).trades
    assert tr.iloc[0].entry_date == prices["AAA"].index[261]
    assert tr.iloc[0].reason == "time_stop"
    assert tr.iloc[0].days == 10


def test_market_filter_blocks_entries():
    stock = uptrend()
    prices = {"SPY": make(uptrend(len(stock), 300, -0.001)), "AAA": make(stock)}
    assert len(run_backtest(prices, Config()).trades) == 0


def test_metrics_drawdown():
    eq = pd.Series([100, 120, 60, 90], index=pd.bdate_range("2020-01-01", periods=4))
    assert metrics(eq)["max_drawdown"] == pytest.approx(-0.5)


def test_score_picks_uses_next_open():
    p = {"SPY": make(uptrend(200, 300, 0.001)), "AAA": make(uptrend(200, 10, 0.01))}
    picks = pd.DataFrame([{"date": "2020-01-01", "ticker": "AAA", "source": "test", "direction": "long"}])
    s = score(picks, p)
    assert s.iloc[0].entry == pytest.approx(round(p["AAA"]["Open"].iloc[1], 2))
    assert s.iloc[0]["ret_20d"] > 0
