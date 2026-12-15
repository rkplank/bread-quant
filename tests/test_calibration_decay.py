"""Calibration (forecast distribution), volatility decay and the paper straddle overlay, on fake data."""
import numpy as np
import pandas as pd

import vol_decay as vd
import vol_radar as vr
from bread.radar_log import calibration_summary, score_list, window_range
from straddle_paper import settle, summarize


def _shock_prices(n_t=40, n_days=900, phi=0.7, seed=0):
    """Stocks with persistent base vol plus shocks whose excess vol shrinks by phi each day."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2016-01-01", periods=n_days)
    out = {}
    for j in range(n_t):
        base = 0.008 + 0.03 * j / n_t
        shock = rng.random(n_days) < 0.012
        vol, e = np.empty(n_days), 0.0
        for i in range(n_days):
            e = e * phi + (rng.uniform(2, 5) if shock[i] else 0)
            vol[i] = base * (1 + e)
        c = 50 * np.exp(np.cumsum(rng.normal(0, vol)))
        span = np.abs(rng.normal(0, vol)) * c + 0.3 * vol * c
        v = rng.integers(1e6, 2e6, n_days).astype(float) * np.where(shock, 4, 1)
        out[f"T{j}"] = pd.DataFrame({"Open": c, "High": c + span, "Low": c - span, "Close": c, "Volume": v}, index=idx)
    return out


def _setup():
    p = vr.panels(_shock_prices())
    el = p["atr"].notna()
    return p, el, pd.Timestamp("2018-09-01")


def test_forecast_distribution_is_calibrated_out_of_sample():
    p, el, split = _setup()
    y = vr.forward_range(p["high"], p["low"], p["close"], 1).where(el)
    ex = {k: p[k] for k in vr.FLAGS}
    dist = vr.fit_dist(p, el, y, split, 1, ex)
    fc = {k: v.where(el) for k, v in dist.forecast(p, el, ex).items()}
    oos = y.index[y.index >= split][:-1]
    c = vr.calibration(fc, y, oos)
    assert abs(c["realized/mean"] - 1) < 0.05
    assert abs(c["inside p10-p90"] - 0.80) < 0.04 and abs(c["below p50"] - 0.5) < 0.04
    assert c["realized/old point"] > 1.05            # exp(log forecast) is a median: it understates the mean
    ok = fc["p50"].notna()
    assert (fc["p10"] <= fc["p50"])[ok].all().all() and (fc["p50"] <= fc["p90"])[ok].all().all()
    top = vr.calibration(fc, y, oos, rank=fc["median_raw"], top=5)
    assert top["n"] == 5 * len(oos)


def test_decay_model_recovers_half_life_and_beats_flat_forecast():
    p, el, split = _setup()
    df = vd.event_table(p, vd.shock_events(p, el))
    df["har_1d"] = np.exp(df["x1"]) * df["b"]          # stand-in: "tomorrow looks like today"
    is_df, oos = df[df.index.get_level_values("date") < split], df[df.index.get_level_values("date") >= split]
    m = vd.fit_decay(is_df)
    hl = m.half_life(is_df[vd.X_COLS].median())
    assert 1.2 < hl < 3.0                               # true half-life of the excess: ln 0.5 / ln 0.7 = 1.9
    path = m.path(is_df[vd.X_COLS].median())
    assert path.iloc[0] > path.iloc[4] > path.iloc[9]   # range fades
    sc = vd.score_forecasts(oos, m)
    assert sc.loc["sum 1-10", "decay model err"] < sc.loc["sum 1-10", "flat HAR err"]
    assert abs(sc.loc["sum 1-10", "decay model bias"] - 1) < 0.1


def test_window_range_and_calibration_summary():
    idx = pd.bdate_range("2026-12-07", periods=8)
    c = pd.DataFrame({"A": [100.0, 101, 103, 99, 100, 102, 104, 101]}, index=idx)
    f = {"Close": c, "High": c + 1, "Low": c - 1}
    w = window_range(f, idx[0], 3)
    assert np.isclose(w["A"], (104 - 98) / 100)
    assert np.isnan(window_range(f, idx[0], 3, complete_through=idx[2])["A"])   # only 2 sessions done
    rng = pd.DataFrame({"A": [np.nan, 0.05]}, index=idx[:2])
    picks = pd.DataFrame([{"list_date": "2026-12-07", "source": "radar", "rank": 1, "ticker": "A", "exp_1d": 0.04,
                           "mean_1d": 0.045, "p10_1d": 0.02, "p90_1d": 0.08, "exp_5d": 0.1, "mean_5d": 0.11}])
    sc = score_list(picks, idx[1], rng, rng, rng.notna(), {5: pd.Series({"A": 0.12}), 10: pd.Series(dtype=float)})
    assert sc["in_band_1d"].iat[0] and np.isclose(sc["range_5d"].iat[0], 0.12)
    cal = calibration_summary(sc)
    assert np.isclose(cal.loc["1-day", "realized/mean"], 0.05 / 0.045)
    assert np.isclose(cal.loc["5-day", "realized/point"], 1.2) and "10-day" not in cal.index


def test_straddle_settle_costs_and_split():
    log = pd.DataFrame([
        # A: straddle costs 5% of a $100 stock, stock ends at 110 -> payoff 10 * 0.98
        {"date": "2026-12-11", "ticker": "A", "radar_rank": 1, "price": 100.0, "atm_strike": 100.0,
         "straddle_near_pct": 0.05, "straddle_ask_pct": 0.055, "expiry_near": "2026-12-18",
         "mean_5d": 0.15, "reports_10d": False},
        # B: same cost, stock doesn't move -> loses it all
        {"date": "2026-12-11", "ticker": "B", "radar_rank": 30, "price": 100.0, "atm_strike": 100.0,
         "straddle_near_pct": 0.05, "straddle_ask_pct": np.nan, "expiry_near": "2026-12-18",
         "mean_5d": 0.05, "reports_10d": True},
    ])
    idx = pd.bdate_range("2026-12-11", "2026-12-18")
    closes = pd.DataFrame({"A": np.linspace(100, 110, len(idx)), "B": 100.0}, index=idx)
    out = settle(log, closes, idx[-1]).set_index("ticker")
    comm = 3 * 0.65 / 100
    assert np.isclose(out.at["A", "ret_mid"], (9.8 - 5 - comm) / (5 + comm))
    assert np.isclose(out.at["A", "ret_ask"], (9.8 - 5.5 - comm) / (5.5 + comm))
    assert np.isnan(out.at["B", "ret_ask"]) and out.at["B", "ret_mid"] < -0.99
    assert out.at["A", "radar_vs_iv"] == "radar > IV" and out.at["B", "radar_vs_iv"] == "radar <= IV"
    s = summarize(out.reset_index())
    assert s.loc["radar top 25", "straddles"] == 1 and s.loc["earnings within 10 days", "straddles"] == 1
    assert (settle(log, closes, idx[-3])["status"] == "open").all()            # expiry not reached yet
