import numpy as np
import pandas as pd

import bread.iv as iv


def test_atm_picks_nearest_common_strike_and_mid():
    calls = pd.DataFrame({"strike": [95.0, 100, 105], "bid": [6, 2, 0.5], "ask": [6.4, 2.2, 0.7],
                          "lastPrice": [6, 2, 0.6], "impliedVolatility": [0.5, 0.40, 0.45]})
    puts = pd.DataFrame({"strike": [100.0, 105], "bid": [0, 5], "ask": [0, 5.4],
                         "lastPrice": [2.5, 5.2], "impliedVolatility": [0.44, 0.5]})
    a = iv.atm(calls, puts, spot=101.0)
    assert a["strike"] == 100.0
    assert np.isclose(a["straddle_pct"], (2.1 + 2.5) / 101)    # put has no quote -> last price
    assert np.isclose(a["iv"], 0.42) and a["quoted"] is False


def test_pick_expiries_skips_too_close_and_finds_30_day():
    exps = ["2026-12-15", "2026-12-18", "2026-12-26", "2027-01-08", "2027-01-15", "2027-02-19"]
    near, e30 = iv.pick_expiries(exps, pd.Timestamp("2026-12-13"))
    assert near == "2026-12-18" and e30 == "2027-01-15"


def test_log_iv_appends_and_replaces_same_night(tmp_path, monkeypatch):
    monkeypatch.setattr(iv, "snapshot", lambda t, s, d: {"atm_iv_near": 0.6, "straddle_near_pct": 0.08, "quoted": True})
    radar = pd.DataFrame({"price": [10.0, 20.0], "exp_1d": [0.1, 0.08], "exp_5d": [0.2, 0.15],
                          "exp_10d": [0.3, 0.2], "atr_pct": [0.1, 0.07], "reports_10d": [True, False]}, index=["A", "B"])
    path = tmp_path / "iv.csv"
    iv.log_iv(radar, pd.Timestamp("2026-12-11"), path, verbose=False)
    iv.log_iv(radar, pd.Timestamp("2026-12-11"), path, verbose=False)
    out = iv.log_iv(radar.iloc[:1], pd.Timestamp("2026-12-14"), path, verbose=False)
    assert len(out) == 3 and out["radar_rank"].tolist() == [1, 2, 1]
    assert list(out.columns) == iv.COLUMNS


def test_wings_round_outward_and_need_a_live_ask():
    strikes = [80.0, 85, 90, 95, 100, 105, 110, 115, 120]
    calls = pd.DataFrame({"strike": strikes, "bid": [0.1] * 9, "ask": [0.2] * 8 + [0.0], "lastPrice": [0.15] * 9})
    puts = pd.DataFrame({"strike": strikes, "bid": [0.3] * 9, "ask": [0.4] * 9, "lastPrice": [0.35] * 9})
    w = iv.wings(calls, puts, k=100.0, mid=12.0, spot=100.0)
    assert w["wing_call_strike"] == 115.0 and w["wing_put_strike"] == 85.0      # 112 -> 115, 88 -> 85
    assert np.isclose(w["wing_call_ask_pct"], 0.002) and np.isclose(w["wing_put_bid_pct"], 0.003)
    w2 = iv.wings(calls, puts, k=100.0, mid=17.0, spot=100.0)                   # 117 -> 120, which has no ask
    assert w2["wing_call_strike"] == 120.0 and np.isnan(w2["wing_call_ask_pct"])
    assert iv.wings(calls, puts, k=100.0, mid=30.0, spot=100.0) == {}            # nothing listed that far out


def test_atm_carries_wings():
    strikes = [90.0, 95, 100, 105, 110]
    calls = pd.DataFrame({"strike": strikes, "bid": [10, 5.8, 2.0, 0.6, 0.1], "ask": [10.4, 6.2, 2.2, 0.8, 0.2]})
    puts = pd.DataFrame({"strike": strikes, "bid": [0.1, 0.6, 2.0, 5.8, 10], "ask": [0.2, 0.8, 2.2, 6.2, 10.4]})
    a = iv.atm(calls, puts, spot=100.0)
    assert np.isclose(a["straddle_pct"], 0.042)
    assert a["wing_call_strike"] == 105.0 and a["wing_put_strike"] == 95.0     # mid 4.2 -> 104.2 / 95.8, rounded out
