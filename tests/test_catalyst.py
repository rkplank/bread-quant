import numpy as np
import pytest
import pandas as pd

from bread.sectors import parse_gics_table
from catalyst_test import (MODELS, calendar_flags, classify_events, dedupe_mask, forward_value, history_term,
                           peer_flags, run)
from vol_radar import panels

SESS = pd.bdate_range("2026-01-05", "2026-01-16")       # Mon Jan 5 .. Fri Jan 16


def test_classify_events_timing_and_positions():
    ev = pd.DataFrame({"ticker": ["A", "B", "C", "D"], "accepted": pd.to_datetime([
        "2026-01-06 07:00",     # before the open Tue: reacts Tue, radar flags Mon
        "2026-01-06 16:10",     # after the close Tue: reacts Wed, flags Tue
        "2026-01-07 11:30",     # mid-session Wed: radar assumes Thu; may really have been Wed
        "2026-01-10 10:00",     # Saturday: reacts Mon
    ])})
    out = classify_events(ev, SESS).set_index("ticker")
    assert out["kind"].tolist() == ["BMO", "AMC", "MKT", "AMC"]
    assert SESS[out.at["A", "react"]] == pd.Timestamp("2026-01-06") and SESS[out.at["A", "eve"]] == pd.Timestamp("2026-01-05")
    assert SESS[out.at["B", "react"]] == pd.Timestamp("2026-01-07")
    assert SESS[out.at["C", "react"]] == pd.Timestamp("2026-01-08")          # live radar rule
    assert SESS[out.at["C", "alt_react"]] == pd.Timestamp("2026-01-07")      # the filing day itself
    assert SESS[out.at["C", "alt_eve"]] == pd.Timestamp("2026-01-06")
    assert SESS[out.at["D", "react"]] == pd.Timestamp("2026-01-12") and out.at["D", "alt_eve"] == -1


def test_history_uses_only_earlier_reports_and_shrinks():
    ev = pd.DataFrame({"ticker": ["A"] * 4, "eve": [10, 12, 80, 150]})     # 12 is a repeat filing of report 10
    log_int = np.log(np.array([4.0, 9.0, 2.0, 1.0]))
    keep = dedupe_mask(ev)
    assert keep.tolist() == [True, False, True, True]
    x = history_term(ev, log_int, keep, gm_log=0.0)
    assert x[0] == 0 and x[1] == 0                                           # nothing earlier
    assert np.isclose(x[2], 1 / 3 * np.log(4.0))                             # one report, weight 1/(1+2)
    assert np.isclose(x[3], 2 / 4 * np.mean(np.log([4.0, 2.0])))             # repeat filing 12 never counts


def test_peer_flags_exclude_own_report_and_mark_bellwethers():
    idx = pd.bdate_range("2026-01-05", periods=3)
    earn = pd.DataFrame({"A": [True, False, False], "B": [False, False, False], "C": [False, True, False],
                         "D": [True, False, False]}, index=idx)
    dv = pd.DataFrame({"A": [5e8] * 3, "B": [1e8] * 3, "C": [9e8] * 3, "D": [1e9] * 3}, index=idx)
    groups = pd.Series({"A": "semis", "B": "semis", "C": "semis", "D": "banks"})
    peer, big = peer_flags(earn, dv, groups)
    assert peer.iloc[0].tolist() == [False, True, True, False]               # A reports: B and C are peers; D alone
    assert big.iloc[0].tolist() == [False, True, False, False]               # A out-trades B, not C
    assert peer.iloc[1].tolist() == [True, True, False, False]


def test_forward_value_takes_window_max():
    idx = pd.bdate_range("2026-01-05", periods=5)
    v = pd.DataFrame({"A": [np.nan, np.nan, -0.5, np.nan, 0.7]}, index=idx)
    assert forward_value(v, 2)["A"].tolist()[:4] == [np.nan, -0.5, -0.5, 0.7] or \
        np.allclose(forward_value(v, 2)["A"].fillna(99).to_numpy(), [99, -0.5, -0.5, 0.7, 0.7])


def test_parse_gics_table_finds_columns():
    junk = pd.DataFrame({"x": [1]})
    t = pd.DataFrame({"Symbol": ["BRK.B", "MU"], "Security": ["Berkshire", "Micron"],
                      "GICS Sector": ["Financials", "Information Technology"],
                      "GICS Sub-Industry": ["Multi-Sector Holdings", "Semiconductors"]})
    out = parse_gics_table([junk, t])
    assert out["ticker"].tolist() == ["BRK-B", "MU"]
    assert out["sub_industry"].tolist() == ["Multi-Sector Holdings", "Semiconductors"]


def test_calendar_flags_reads_holidays_off_the_calendar():
    s = pd.bdate_range("2025-11-20", "2026-01-06").difference(pd.to_datetime(["2025-11-27", "2025-12-25", "2026-01-01"]))
    f = calendar_flags(s)
    assert f["half day"][pd.Timestamp("2025-11-28")] and f["half day"][pd.Timestamp("2025-12-24")]
    assert f["next to a holiday"][pd.Timestamp("2025-11-26")] and f["next to a holiday"][pd.Timestamp("2025-12-26")]
    assert f["Dec 26-31"][pd.Timestamp("2025-12-29")] and not f["Dec 26-31"][pd.Timestamp("2025-12-26")]


def _simulated_market(n=240, seed=3, planted=True):
    """Planted structure: per-stock earnings multipliers (1.4x-5x), mid-session 8-Ks that really reacted on the
    filing day, and a 1.35x range spillover to same-group peers on a report day. planted=False: one flat 2.5x
    earnings multiplier, mid-session 8-Ks react the next day (as the radar assumes), no peer spillover."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2017-01-02", "2021-06-30")
    T = len(idx)
    names = [f"T{j:03d}" for j in range(n)]
    sig = rng.uniform(0.01, 0.035, n)
    mult = rng.uniform(1.4, 5.0, n) if planted else np.full(n, 2.5)
    group = pd.Series([f"g{j % 24}" for j in range(n)], index=names)
    lr = np.zeros((T, n))
    z = np.zeros(n)
    for t in range(T):
        z = 0.8 * z + rng.normal(0, 0.25, n)
        lr[t] = np.log(sig) + z
    rng_mult = np.ones((T, n))
    rows = []
    for j, tk in enumerate(names):
        for r in range(int(rng.integers(5, 60)), T - 2, 63):
            kind = rng.choice(["BMO", "AMC", "MKT"], p=[0.4, 0.45, 0.15])
            rng_mult[r, j] *= mult[j] * np.exp(rng.normal(0, 0.25))
            if planted:
                peers = np.where(group.to_numpy() == group.iloc[j])[0]
                rng_mult[r, peers[peers != j]] *= 1.35
            day = idx[r]
            mkt_day = day if planted else idx[r - 1]                  # planted: press release pre-open, 8-K mid-day
            ts = {"BMO": day + pd.Timedelta(hours=7), "AMC": idx[r - 1] + pd.Timedelta(hours=16, minutes=30),
                  "MKT": mkt_day + pd.Timedelta(hours=11)}[kind]
            rows.append((tk, ts))
    rngs = np.exp(lr) * rng_mult
    prices = {}
    for j, tk in enumerate(names):
        c = 50 * np.exp(np.cumsum(rng.normal(0, 1, T) * rngs[:, j] * 0.4))
        span = rngs[:, j] * c
        prices[tk] = pd.DataFrame({"Open": c, "High": c + span / 2, "Low": c - span / 2, "Close": c,
                                   "Volume": np.full(T, 1e6)}, index=idx)
    ev = classify_events(pd.DataFrame(rows, columns=["ticker", "accepted"]), idx)
    return prices, ev, group


def test_run_end_to_end_recovers_planted_effects(capsys):
    prices, ev, group = _simulated_market()
    p = panels(prices)
    eligible = (p["dollar_vol"] >= 20e6) & (p["close"] >= 5)
    res = run(p, eligible, ev, group, top=25, universe="simulated")
    m0, m1, m2, m3, m4 = MODELS
    assert res[1][m1]["w"]["earn_mkt_prev"] > 0                      # the late-dated mid-day 8-Ks get picked up
    assert res[1][m1]["lift_heavy"] >= res[1][m0]["lift_heavy"]
    assert res[1][m2]["night_ic"] > res[1][m1]["night_ic"] + 0.05     # own history ranks earnings movers
    assert res[1][m2]["w"]["earn_hist"] > 0
    assert res[1][m3]["w"]["peer"] > 0                                # planted peer spillover
    out = capsys.readouterr().out
    assert "Pre-registered verdicts" in out and "Holiday check" in out


def test_rules_do_not_pass_on_data_without_the_effects():
    prices, ev, group = _simulated_market(planted=False)
    p = panels(prices)
    eligible = (p["dollar_vol"] >= 20e6) & (p["close"] >= 5)
    from catalyst_test import verdicts
    res = run(p, eligible, ev, group, top=25, universe="null")
    v = verdicts(res, "null")
    assert not v["H1 timing"] and not v["H2 own history"] and not v["H3 peers"]


def test_next_report_history_and_live_extras():
    from catalyst_test import build_features, live_extras, next_report_history
    prices, ev, group = _simulated_market(n=60)
    p = panels(prices)
    eligible = (p["dollar_vol"] >= 20e6) & (p["close"] >= 5)
    F = build_features(p, eligible, ev, pd.Series(dtype=object))
    hist = next_report_history(ev, F)
    # stocks with bigger planted earnings multipliers get a bigger history term
    assert hist.notna().all() and hist.std() > 0.1
    last = p["close"].index[-1]
    cols = p["close"].columns
    window = pd.Series(False, index=cols)
    window[cols[:3]] = True
    when = pd.Series("", index=cols)
    when[cols[0]] = "BMO"
    ex = live_extras(F, p, 1, last, window, when, hist)
    assert bool(ex["earn_bmo"].at[last, cols[0]]) and not bool(ex["earn_amc"].at[last, cols[0]])
    assert bool(ex["earn_amc"].at[last, cols[1]]) and bool(ex["earn_amc"].at[last, cols[2]])
    assert ex["earn_hist"].at[last, cols[1]] == pytest.approx(hist[cols[1]])
    assert set(ex) == {"earn_bmo", "earn_amc", "earn_mkt", "earn_mkt_prev", "earn_hist", "shock_d1", "shock_d23"}
