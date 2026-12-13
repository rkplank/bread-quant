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
