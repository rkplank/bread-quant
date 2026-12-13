import numpy as np
import pandas as pd

from zip_rules import cooldown, first, forward, signals, study


def frame(close, vol=None):
    idx = pd.bdate_range("2015-01-01", periods=len(close))
    c = pd.Series(close, index=idx, dtype=float)
    v = pd.Series(vol if vol is not None else 1e6, index=idx, dtype=float)
    return pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * 0.99, "Close": c, "Volume": v})


def panel(**series):
    return {k: pd.DataFrame({t: d[k] for t, d in series.items()}) for k in ("Open", "High", "Low", "Close", "Volume")}


def test_first_only_marks_turn_on():
    s = pd.DataFrame({"a": [False, True, True, False, True]})
    assert first(s)["a"].tolist() == [False, True, False, False, True]


def test_cooldown_spaces_events():
    s = pd.DataFrame({"a": [True, True, False, True, False, True]})
    assert cooldown(s, 3)["a"].tolist() == [True, False, False, True, False, False]


def test_forward_is_next_open_to_close_h_later():
    p = panel(x=frame([10, 11, 12, 13]))
    assert forward(p, 2)["x"].iloc[0] == 12 / 11 - 1


def test_death_and_golden_cross_fire_once():
    up = np.linspace(50, 150, 300)
    down = np.linspace(150, 60, 200)
    p = panel(x=frame(np.r_[up, down]))
    s = signals(p)
    assert s["death_cross"]["x"].sum() == 1
    assert s["death_cross"]["x"].idxmax() > p["Close"].index[300]
    assert s["golden_cross"]["x"].sum() == 0          # trend was never below before


def test_drawdown_40_fires_on_first_cross_only():
    c = np.r_[np.full(260, 100.0), np.linspace(100, 50, 50), np.full(20, 70.0), np.full(20, 55.0)]
    s = signals(panel(x=frame(c)))
    assert s["drawdown_40"]["x"].sum() == 2               # down through 60, back above, down again


def test_study_edge_zero_when_signal_is_random_day_on_flat_market():
    rng = np.random.default_rng(0)
    n = 600
    spy = frame(100 * np.cumprod(1 + rng.normal(0, 0.01, n)))
    x = frame(100 * np.cumprod(1 + rng.normal(0, 0.01, n)))
    p = panel(SPY=spy, X=x)
    elig = pd.DataFrame(True, index=p["Close"].index, columns=["SPY", "X"])
    elig["SPY"] = False
    always = {"all": elig.copy()}
    res = study(p, always, elig, "SPY", pd.Timestamp("2016-01-01"), cool=1)
    assert np.allclose(res["edge_10"].to_numpy(), 0, atol=1e-12)


def test_weekly_streak_marks_fifth_down_week():
    from zip_rules import weekly_streak
    idx = pd.bdate_range("2020-01-01", periods=60)
    c = pd.DataFrame({"x": np.r_[np.full(5, 100.0), np.linspace(100, 60, 30), np.full(25, 60.0)]}, index=idx)
    w = weekly_streak(c, 5)
    assert w["x"].sum() == 1 and w.index[w["x"]][0] == pd.Timestamp("2020-02-07")


def test_vix_signal_trades_qqq():
    n = 400
    vix = np.full(n, 15.0)
    vix[300] = 40.0
    p = panel(SPY=frame(np.linspace(100, 120, n)), QQQ=frame(np.linspace(100, 130, n)), **{"^VIX": frame(vix)})
    s = signals(p)
    assert s["vix_35"]["^VIX"].sum() == 1
    elig = pd.DataFrame(False, index=p["Close"].index, columns=p["Close"].columns)
    res = study(p, {"vix_35": s["vix_35"]}, elig, "SPY", pd.Timestamp("2015-06-01"), cool=1)
    assert res["n"].sum() == 1
