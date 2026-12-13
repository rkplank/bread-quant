import numpy as np
import pandas as pd
import pytest

from bread.earnings import events_to_panel, parse_filings, reaction_day, reports_tonight, to_eastern, _accepted_et
from bread.overfit import deflated_sharpe, expected_max_sharpe, pbo, probabilistic_sharpe

SESSIONS = pd.bdate_range("2026-01-05", "2026-01-16")  # Mon Jan 5 .. Fri Jan 16


def test_parse_filings_keeps_only_8k_item_202():
    block = {
        "form": ["8-K", "8-K", "10-Q", "8-K/A", "8-K"],
        "items": ["2.02,9.01", "5.02", "", "2.02", "7.01, 2.02"],
        "filingDate": ["2026-01-06", "2026-01-07", "2026-01-08", "2026-01-09", "2026-01-12"],
        "acceptanceDateTime": ["2026-01-06T16:05:00.000Z"] * 5,
    }
    out = parse_filings(block)
    assert out["filed"].tolist() == ["2026-01-06", "2026-01-12"]


def test_accepted_utc_converts_to_eastern_with_dst():
    s = _accepted_et(pd.Series(["2026-01-06T21:05:12.000Z", "2026-07-07T11:30:00.000Z"]))
    et = to_eastern(s)
    assert et.iloc[0] == pd.Timestamp("2026-01-06 16:05:12")   # EST, UTC-5: after close
    assert et.iloc[1] == pd.Timestamp("2026-07-07 07:30:00")   # EDT, UTC-4: pre-open, same-day reaction
    assert reaction_day(et.iloc[1], pd.bdate_range("2026-07-06", "2026-07-10")) == pd.Timestamp("2026-07-07")


def test_reaction_day_after_close_is_next_session_and_preopen_is_same():
    assert reaction_day(pd.Timestamp("2026-01-06 16:05"), SESSIONS) == pd.Timestamp("2026-01-07")
    assert reaction_day(pd.Timestamp("2026-01-07 07:00"), SESSIONS) == pd.Timestamp("2026-01-07")
    assert reaction_day(pd.Timestamp("2026-01-07 11:00"), SESSIONS) == pd.Timestamp("2026-01-08")
    # Friday after close and Saturday filings both react Monday
    assert reaction_day(pd.Timestamp("2026-01-09 16:30"), SESSIONS) == pd.Timestamp("2026-01-12")
    assert reaction_day(pd.Timestamp("2026-01-10 10:00"), SESSIONS) == pd.Timestamp("2026-01-12")


def test_panel_flags_the_evening_before_the_reaction():
    ev = {"AAA": [pd.Timestamp("2026-01-06 16:05")], "BBB": [pd.Timestamp("2026-01-08 06:30")]}
    p = events_to_panel(ev, SESSIONS)
    assert p["AAA"].sum() == 1 and p.loc["2026-01-06", "AAA"]
    assert p["BBB"].sum() == 1 and p.loc["2026-01-07", "BBB"]


def test_reports_tonight_from_upcoming():
    up = pd.DataFrame({"next_earnings": ["2026-01-06", "2026-01-07", "2026-01-07", "2026-01-06"],
                       "when": ["AMC", "BMO", "AMC", "BMO"]}, index=list("ABCD"))
    r = reports_tonight(up, pd.Timestamp("2026-01-06"), pd.Timestamp("2026-01-07"))
    assert r.tolist() == [True, True, False, False]


def test_expected_max_sharpe_grows_with_trials():
    assert expected_max_sharpe(1, 0.1) == 0
    assert 0 < expected_max_sharpe(10, 0.1) < expected_max_sharpe(100, 0.1)


def test_psr_and_dsr_behave():
    rng = np.random.default_rng(0)
    good = rng.normal(0.002, 0.01, 2000)    # daily Sharpe 0.2 (~3/yr): clearly real
    noise = rng.normal(0.0, 0.01, 2000)
    assert probabilistic_sharpe(good) > 0.99
    assert deflated_sharpe(good, n_trials=50) > 0.95
    assert deflated_sharpe(noise, n_trials=50) < 0.5


def test_pbo_high_for_pure_noise_low_for_real_edge():
    rng = np.random.default_rng(1)
    noise = pd.DataFrame(rng.normal(0, 0.01, (800, 20)))
    assert pbo(noise, n_splits=8) > 0.3
    edge = noise.copy()
    edge[0] += 0.003
    assert pbo(edge, n_splits=8) < 0.1
