import numpy as np
import pandas as pd

from bread.radar_log import append_scores, day_measures, save_list, score_list, summarize

DATES = pd.bdate_range("2026-11-02", periods=25)


def frames(n=20):
    rng = np.random.default_rng(0)
    tick = [f"T{i}" for i in range(n)]
    c = pd.DataFrame(100 + rng.normal(0, 1, (len(DATES), n)).cumsum(0), index=DATES, columns=tick)
    c.iloc[-1, 0] = c.iloc[-2, 0] * 1.20               # T0: +20% on the last day
    h, l = c * 1.01, c * 0.99
    h.iloc[-1, 0] = c.iloc[-1, 0] * 1.02
    v = pd.DataFrame(1e6, index=DATES, columns=tick)
    v["T19"] = 10.0                                    # illiquid: never eligible
    return {"Open": c, "High": h, "Low": l, "Close": c, "Volume": v}


def test_measures_and_eligibility_use_prior_data():
    r, m, e = day_measures(frames())
    assert np.isclose(m.iloc[-1]["T0"], 0.20)
    assert r.iloc[-1]["T0"] >= 0.20                    # true range includes the gap
    assert not e["T19"].any()
    assert not e.iloc[:15].any().any()                 # needs ~15 days of dollar volume first


def test_score_and_summary_flag_the_top_mover():
    r, m, e = day_measures(frames())
    picks = pd.DataFrame({"ticker": ["T0", "T1", "T19"], "rank": [1, 2, 3], "group": ["a", "b", "b"],
                          "list_date": "x", "source": "watch", "exp_1d": 0.1})
    sc = score_list(picks, DATES[-1], r, m, e)
    t0 = sc.set_index("ticker").loc["T0"]
    assert t0["range_pctile"] == 100 and t0["top10_range"]
    assert sc["universe_n"].iat[0] == 19
    s = summarize(sc, r, e)
    assert s["lift"] > 1 and s["groups"] == 2


def test_save_and_upsert_replace_same_keys(tmp_path):
    p = tmp_path / "l.csv"
    save_list(pd.DataFrame({"ticker": ["A", "B"]}), "2026-12-11", "radar", p)
    save_list(pd.DataFrame({"ticker": ["C"]}), "2026-12-11", "radar", p)
    save_list(pd.DataFrame({"ticker": ["A"]}), "2026-12-11", "watch", p)
    df = pd.read_csv(p)
    assert sorted(df["ticker"]) == ["A", "C"]
    s = tmp_path / "s.csv"
    row = {"list_date": "2026-12-11", "source": "radar", "ticker": "A", "partial": "y", "range_pct": 0.01}
    append_scores(pd.DataFrame([row]), s)
    append_scores(pd.DataFrame([{**row, "partial": "", "range_pct": 0.02}]), s)
    out = pd.read_csv(s)
    assert len(out) == 1 and out["range_pct"].iat[0] == 0.02
