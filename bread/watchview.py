"""How the nightly radar list is presented: groups instead of 25 lookalike names, gap names apart, a plan file.

The model's ranking is untouched. This only changes what you look at:
  - correlated names are grouped (60-day market-adjusted daily-return correlation), one per group,
    so 11 semis read as one idea, not 11
  - names reporting earnings tonight go in their own section: their range is mostly the opening gap,
    which you can't enter at 9:36 with a stop
  - a plan file per night with a blank bias, invalidation and 9:15 news line for every representative
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CORR_MIN = 0.4      # join a group only if market-adjusted correlation with every member is at least this
LOOKBACK = 60       # trading days of returns used for the correlation


def residuals(returns: pd.DataFrame, market: pd.Series | None) -> pd.DataFrame:
    """Strip the market out of each name's daily returns (beta-adjusted). In a risk-off tape every
    high-beta stock moves together, so raw correlation lumps oil services in with semis."""
    if market is None:
        return returns
    m = market.reindex(returns.index)
    out = {}
    for t in returns:
        y = returns[t]
        ok = y.notna() & m.notna()
        if ok.sum() < 20:
            out[t] = y * np.nan
            continue
        beta = np.cov(y[ok], m[ok])[0, 1] / m[ok].var()
        out[t] = y - beta * m
    return pd.DataFrame(out)


def cluster(returns: pd.DataFrame, order: list[str], corr_min: float = CORR_MIN,
            market: pd.Series | None = None) -> pd.Series:
    """Greedy grouping in rank order on market-adjusted returns: a name joins an existing group only
    if its correlation with EVERY member is >= corr_min (complete linkage, so groups can't chain
    from semis to oil to cloud); among the groups it qualifies for, the one with the highest average.
    Returns ticker -> group number (1 = the group of the top-ranked name)."""
    c = residuals(returns.reindex(columns=order), market).corr(min_periods=20)
    groups: list[list[str]] = []
    for t in order:
        best, best_avg = None, -1.0
        for g in groups:
            cs = [c.at[t, u] for u in g]
            if all(pd.notna(x) and x >= corr_min for x in cs) and np.mean(cs) > best_avg:
                best, best_avg = g, float(np.mean(cs))
        if best is None:
            groups.append([t])
        else:
            best.append(t)
    return pd.Series({t: i + 1 for i, g in enumerate(groups) for t in g}).reindex(order)


def view(table: pd.DataFrame, gap: pd.Series, groups: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """table: the radar table in rank order (index = ticker). gap: True if the name reports tonight.
    Returns (tradeable: one row per group, its best non-gap name, with the rest listed; gap names)."""
    gap = gap.reindex(table.index).fillna(False).astype(bool)
    rows = []
    for gid in pd.unique(groups[~gap].values):
        members = [t for t in table.index if groups[t] == gid and not gap[t]]
        rep = members[0]
        rows.append({"ticker": rep, "group": int(gid), "names_in_group": len(members),
                     "also": " ".join(members[1:]), **table.loc[rep].to_dict()})
    trade = pd.DataFrame(rows).set_index("ticker") if rows else pd.DataFrame()
    return trade, table[gap]


def plan_markdown(session: str, trade: pd.DataFrame, gaps: pd.DataFrame) -> str:
    out = [f"# Plan for {session}", "",
           "Fill in every BIAS and INVALIDATION line tonight. A name without a written invalidation doesn't get traded.",
           "Invalidation = the price or event that proves the idea wrong (e.g. \"loses Friday's low\", \"SMH red at 9:35\").",
           "When it hits, you're out or you don't enter, whatever you believe about the company.", "",
           "**9:15 pre-market refresh:** check Fidelity News for every name below, check the pre-market gap vs the",
           "expected range, and cross out any name with news you can't explain (VSAT, Dec 11: 9x volume, no known cause).",
           "**9:36:** `python in_play.py --watch <names>`, then `python direction.py` (log your side for every name, "
           "including the ones you skip).", "",
           "## Tradeable at 9:36 (one per group)", ""]
    for t, r in trade.iterrows():
        also = f"; same group: {r['also']}" if r.get("also") else ""
        out += [f"### {t}  (group {r['group']}, {r['names_in_group']} name(s){also})",
                f"- Expected range {r.get('expected_range', '')} (80% band {r.get('range_80%', '?')}), 5-day {r.get('exp_5d', '')};"
                f" price {r.get('price', '')}; "
                f"ATR {r.get('ATR%', '')}%; today {r.get('today_move', '')}"
                + (f"; {r['in_progress']}" if r.get("in_progress") else ""),
                "- BIAS (long / short / none):",
                "- INVALIDATION:",
                "- 9:15 news / pre-market:", ""]
    if len(gaps):
        out += ["## Earnings gap names (report tonight): watch only", "",
                "Most of the expected range is the opening gap. There is no 9:36 entry with a sane stop.", ""]
        for t, r in gaps.iterrows():
            out.append(f"- {t}: expected range {r.get('expected_range', '')}, price {r.get('price', '')}")
        out.append("")
    return "\n".join(out)


def write_plan(path: Path, text: str) -> None:
    """Never overwrite a plan you already filled in: if it has text after BIAS / INVALIDATION, keep it."""
    if path.exists():
        old = path.read_text()
        filled = any(line.split(":", 1)[1].strip() for line in old.splitlines()
                     if line.startswith(("- BIAS", "- INVALIDATION")) and ":" in line)
        if filled:
            path.with_suffix(".new.md").write_text(text)
            return
    path.parent.mkdir(exist_ok=True)
    path.write_text(text)
