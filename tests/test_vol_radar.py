import numpy as np
import pandas as pd

from bread.earnings import reports_tonight, reports_within
from bread.universe import sp500_ever, sp500_membership, yahoo_symbol
from vol_radar import evaluate, fit, forward_any, forward_range, panels, predict

DATES = pd.bdate_range("2026-01-05", periods=8)


def test_forward_range_one_day_is_true_range():
    c = pd.DataFrame({"A": [100.0, 104, 101, 99, 100, 102, 103, 101]}, index=DATES)
    h, l = c + 1, c - 1
    r1 = forward_range(h, l, c, 1)
    tr_next = max(h["A"].iat[1] - l["A"].iat[1], abs(h["A"].iat[1] - c["A"].iat[0]), abs(l["A"].iat[1] - c["A"].iat[0]))
    assert np.isclose(r1["A"].iat[0], tr_next / 100)
    r3 = forward_range(h, l, c, 3)
    assert np.isclose(r3["A"].iat[0], (105 - 98) / 100)      # highs/lows of days 1-3 only
    assert r3["A"].iloc[-3:].isna().all()                    # window runs past the data


def test_forward_any_looks_ahead_h_days_including_today():
    f = pd.DataFrame({"A": [False, False, False, True, False, False, False, False]}, index=DATES)
    out = forward_any(f, 3)["A"].tolist()
    assert out == [False, True, True, True, False, False, False, False]


def test_reports_within_matches_tonight_for_one_session():
    up = pd.DataFrame({"next_earnings": ["2026-01-05", "2026-01-06", "2026-01-08", "2026-01-08", "2026-01-12"],
                       "when": ["AMC", "BMO", "BMO", "AMC", ""]}, index=list("ABCDE"))
    today = pd.Timestamp("2026-01-05")
    s1 = pd.bdate_range("2026-01-06", periods=1)
    assert reports_within(up, today, s1).equals(reports_tonight(up, today, s1[0]))
    s3 = pd.bdate_range("2026-01-06", periods=3)             # Tue-Thu
    assert reports_within(up, today, s3).tolist() == [True, True, True, False, False]


def test_membership_is_point_in_time():
    hist = pd.DataFrame({"date": pd.to_datetime(["2015-01-02", "2016-06-01"]),
                         "tickers": [["AAA", "BBB"], ["AAA", "CCC"]]})
    m = sp500_membership(pd.bdate_range("2015-01-01", "2016-12-30"), ["AAA", "BBB", "CCC"], hist)
    assert not m.loc["2015-01-01"].any()                     # before the first list
    assert m.loc["2016-05-31", "BBB"] and not m.loc["2016-06-01", "BBB"]
    assert m.loc["2016-06-01", "CCC"] and not m.loc["2016-05-31", "CCC"]
    assert sp500_ever("2016-01-01", hist) == ["AAA", "BBB", "CCC"]
    assert sp500_ever("2017-01-01", hist) == ["AAA", "CCC"]
    assert yahoo_symbol("FB") == "META" and yahoo_symbol("BRK.B") == "BRK-B"


def _fake_prices(n_tickers=40, n_days=700, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2018-01-01", periods=n_days)
    out = {}
    for j in range(n_tickers):
        vol = 0.005 + 0.04 * j / n_tickers                    # persistent cross-sectional vol differences
        r = rng.normal(0, vol, n_days)
        c = 50 * np.exp(np.cumsum(r))
        span = np.abs(rng.normal(0, vol, n_days)) * c
        out[f"T{j}"] = pd.DataFrame({"Open": c, "High": c + span, "Low": c - span, "Close": c,
                                     "Volume": rng.integers(1e6, 2e6, n_days).astype(float)}, index=idx)
    return out


def test_har_fit_beats_random_on_synthetic_vol_clusters():
    p = panels(_fake_prices())
    elig = p["close"].notna()
    split = p["close"].index[450]
    for h in (1, 5):
        y = forward_range(p["high"], p["low"], p["close"], h)
        beta, keys = fit(p, elig, y, split, h, {k: p[k] for k in ("shock_d1", "shock_d23")})
        assert keys[-2:] == ["shock_d1", "shock_d23"] and len(beta) == len(keys) + 1
        pr = predict(p, elig, beta, {k: p[k] for k in ("shock_d1", "shock_d23")})
        dates = p["close"].index[p["close"].index >= split][:-h]
        # evaluate() needs >= 200 names a day, so check the ranking directly
        ic = pr.loc[dates].rank(axis=1).corrwith(y.loc[dates].rank(axis=1), axis=1).mean()
        assert ic > 0.5


def test_evaluate_counts_top_picks():
    idx = pd.bdate_range("2026-01-05", periods=3)
    cols = [f"T{i}" for i in range(300)]
    y = pd.DataFrame(np.tile(np.arange(300, dtype=float), (3, 1)), index=idx, columns=cols)
    ev = evaluate(y, y, 30, idx)                              # perfect score
    assert ev["days"] == 3 and np.isclose(ev["top30_in_top10%"], 1.0) and ev["rank_corr (IC)"] > 0.99
