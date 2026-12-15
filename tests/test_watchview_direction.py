from datetime import datetime

import numpy as np
import pandas as pd

from bread.watchview import cluster, plan_markdown, view, write_plan
from direction import parse_calls, record, report, score

D = pd.bdate_range("2026-09-01", periods=60)


def test_cluster_groups_correlated_names_in_rank_order():
    rng = np.random.default_rng(0)
    semi = rng.normal(0, 0.02, len(D))
    r = pd.DataFrame({"MU": semi + rng.normal(0, 0.005, len(D)), "RH": rng.normal(0, 0.02, len(D)),
                      "CIEN": semi + rng.normal(0, 0.005, len(D)), "LEU": rng.normal(0, 0.02, len(D))}, index=D)
    g = cluster(r, ["MU", "RH", "CIEN", "LEU"])
    assert g["MU"] == g["CIEN"] == 1 and g["RH"] == 2 and g["LEU"] == 3


def test_view_puts_gap_names_apart_and_picks_best_non_gap_rep(tmp_path):
    t = pd.DataFrame({"expected_range": ["14%", "9%", "8%", "7%"], "price": [1, 2, 3, 4]},
                     index=["ORCL", "MU", "CIEN", "RH"])
    groups = pd.Series({"ORCL": 1, "MU": 1, "CIEN": 1, "RH": 2})
    gap = pd.Series({"ORCL": True})
    trade, gaps = view(t, gap, groups)
    assert list(trade.index) == ["MU", "RH"] and trade.loc["MU", "also"] == "CIEN"
    assert list(gaps.index) == ["ORCL"]
    md = plan_markdown("2026-12-15", trade, gaps)
    assert "### MU" in md and "INVALIDATION" in md and "ORCL" in md
    p = tmp_path / "plan.md"
    write_plan(p, md)
    p.write_text(md.replace("- INVALIDATION:", "- INVALIDATION: loses 700", 1))
    write_plan(p, md)                                   # filled plan is not overwritten
    assert "loses 700" in p.read_text() and p.with_suffix(".new.md").exists()


def test_direction_record_and_score(tmp_path):
    assert parse_calls(["rh=l", "mu=S", "bhf="]) == {"RH": "L", "MU": "S", "BHF": "-"}
    path = tmp_path / "d.csv"
    now = datetime(2026, 12, 14, 9, 36)
    record({"RH": "S", "MU": "L", "BHF": "-"}, pd.Series({"RH": 60.0, "MU": 100.0, "BHF": 27.0}), now, path)
    record({"MU": "S"}, pd.Series({"MU": 100.0}), now, path)          # re-run replaces MU only
    log = pd.read_csv(path, dtype={"date": str})
    assert len(log) == 3 and log.set_index("ticker").at["MU", "call"] == "S"
    idx = pd.bdate_range("2026-12-14", periods=6)
    close = pd.DataFrame({"RH": [54.0] * 6, "MU": [110.0] * 6, "BHF": [29.0] * 6}, index=idx)
    opn = pd.DataFrame({"RH": [62.0] * 6, "MU": [98.0] * 6, "BHF": [26.0] * 6}, index=idx)
    sc = score(log, {"Open": opn, "Close": close}).set_index("ticker")
    assert np.isclose(sc.at["RH", "you_close"], 0.10)                # short, fell 10%
    assert np.isclose(sc.at["MU", "you_close"], -0.10)               # short, rose 10%
    assert np.isclose(sc.at["MU", "base_close"], 0.10)               # baseline long (above open)
    assert np.isnan(sc.at["BHF", "you_close"])
    assert "you right 50%" in report(sc.reset_index())


def test_cluster_strips_the_market_and_does_not_chain():
    rng = np.random.default_rng(1)
    mkt = rng.normal(0, 0.03, len(D))                    # strong common factor (risk-off tape)
    semi = rng.normal(0, 0.02, len(D))
    r = pd.DataFrame({
        "MU": mkt + semi + rng.normal(0, 0.006, len(D)),
        "SNDK": mkt + semi + rng.normal(0, 0.006, len(D)),
        "LBRT": mkt + rng.normal(0, 0.02, len(D)),       # same market beta, no semi factor
        "DOCN": mkt + rng.normal(0, 0.02, len(D)),
    }, index=D)
    raw = cluster(r, list(r))
    assert raw.nunique() < 4                             # raw correlation lumps them together
    g = cluster(r, list(r), market=pd.Series(mkt, index=D))
    assert g["MU"] == g["SNDK"] and g["LBRT"] != g["MU"] and g["DOCN"] not in (g["MU"], g["LBRT"])
