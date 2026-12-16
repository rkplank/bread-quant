"""Price a random sample of the insider test's untestable signals from Tiingo's free tier.

Pre-registered in FINDINGS.md (2026-12-15, "untestable sample") before any Tiingo price was pulled. 81% of the
2006-17 signals can't be priced from Yahoo (mostly companies that vanished later). Instead of assuming what they
did, price a stratified random sample of ~450 and combine it with the testable names.

    python insider_untestable.py sample            # draw the sample once (fixed seed; refuses to redraw)
    python insider_untestable.py fetch --limit 10  # smoke test: 10 names (~12 min at Tiingo's pace)
    python insider_untestable.py report            # coverage so far + (once fetched) the combined estimate
    python insider_untestable.py fetch             # the rest: ~450 names at 48/hour, ~9-10 hours, resumable

Needs SEC_USER_AGENT (the sample step reuses insider_test's cached SEC + Yahoo data) and TIINGO_API_KEY (fetch).
In-sample only. The 2018+ holdout gets the same procedure next month, once, after the symbol quota resets.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from insider_test import PRIMARY, RESULTS, SPLIT, START, cost_for, screen

SEED = 20261215
N_SAMPLE = 450
BUDGET = 490                       # of Tiingo's 500 unique symbols/month: keep a little room
SAMPLE = RESULTS / "insider_untestable_sample.csv"
META = RESULTS / "insider_untestable_sample.json"
MATCH_RATIO = (2 / 3, 1.5)         # Tiingo raw close near the trade date vs the insiders' Form 4 price
MAX_UNPRICED = 0.20                # more of the sample than this unpriced -> estimate is inconclusive
BOOT = 2000


# ---------------------------------------------------------------- sample

def allocate(counts: pd.Series, n: int) -> pd.Series:
    """Proportional allocation of n draws across strata (largest remainder), never more than a stratum holds."""
    raw = counts / counts.sum() * n
    k = np.floor(raw).astype(int)
    for idx in (raw - k).sort_values(ascending=False).index[: n - int(k.sum())]:
        k[idx] += 1
    return np.minimum(k, counts)


def draw_sample(pop: pd.DataFrame, n: int = N_SAMPLE, seed: int = SEED) -> pd.DataFrame:
    """Stratified by signal year, then shuffled (so the first 10 rows are a fair smoke test)."""
    rng = np.random.default_rng(seed)
    pop = pop.sort_values(["signal", "issuer_cik"]).reset_index(drop=True)
    yr = pop["signal"].dt.year
    k = allocate(yr.value_counts().sort_index(), n)
    picks = [rng.choice(np.flatnonzero(yr.values == y), size=int(m), replace=False) for y, m in k.items() if m]
    out = pop.iloc[np.concatenate(picks)]
    return out.iloc[rng.permutation(len(out))].reset_index(drop=True)


def insider_price(buys: pd.DataFrame, cik: int, signal: pd.Timestamp, window: int = 40) -> tuple[float, object]:
    """Value-weighted Form 4 price of the cluster's purchases (filed by the signal, traded within `window` days)
    and the last trade date: used to check that Tiingo's symbol is the same company."""
    b = buys[(buys["issuer_cik"] == cik) & (buys["filed"] <= signal)
             & (buys["trade_date"] >= signal - pd.Timedelta(days=window))]
    if b.empty or b["shares"].sum() <= 0:
        return np.nan, pd.NaT
    return float(b["value"].sum() / b["shares"].sum()), b["trade_date"].max()


def cmd_sample(a) -> None:
    if SAMPLE.exists() and not a.redraw:
        raise SystemExit(f"Sample already drawn ({SAMPLE}). It is drawn once; --redraw only if FINDINGS says why.")
    from insider_test import prepare

    P = prepare(report_only=True)
    ev = P["ev"]
    pop = ev[ev["untestable"].astype(bool) & ev[f"abn_{PRIMARY}"].notna()
             & (ev["signal"] >= START) & (ev["signal"] < SPLIT)].copy()
    s = draw_sample(pop, a.n, SEED)
    px = [insider_price(P["buys"], int(r.issuer_cik), r.signal) for r in s.itertuples()]
    s["insider_px"] = [p for p, _ in px]
    s["insider_trade"] = [d for _, d in px]
    cols = ["issuer_cik", "symbol", "signal", "n_insiders", "value", "insider_px", "insider_trade", "entry", "exit"]
    RESULTS.mkdir(exist_ok=True)
    s[cols].to_csv(SAMPLE, index=False)
    meta = {"seed": SEED, "n": len(s), "population": len(pop),
            "population_by_year": {int(k): int(v) for k, v in pop["signal"].dt.year.value_counts().sort_index().items()},
            "testable_n": int((~ev["untestable"].astype(bool) & ev[f"abn_{PRIMARY}"].notna()
                               & (ev["signal"] >= START) & (ev["signal"] < SPLIT)).sum())}
    META.write_text(json.dumps(meta, indent=1))
    n_sym = s["symbol"].fillna("").map(lambda x: x.strip().upper()).replace("", np.nan).nunique()
    print(f"[sample] {len(s)} of {len(pop):,} untestable 2006-17 signals (seed {SEED}), {n_sym} distinct symbols, "
          f"{s['symbol'].isna().sum()} without a Form 4 symbol. Saved {SAMPLE.name}.")


# ---------------------------------------------------------------- fetch

MAX_TRIES = 2          # Tiingo symbols tried per signal (each costs one of the 500 monthly symbols)


def pick(st: pd.DataFrame, r, alts: list[str], px_fn) -> tuple[str | None, pd.DataFrame | None, str]:
    """Try up to MAX_TRIES covering candidates in order (Form 4 symbol, its Q version, the company's other
    symbols) until one returns prices that pass the Form 4 identity check. px_fn(sym) -> Tiingo frame, an empty
    frame (nothing there), or None (not fetched yet). Returns (symbol, ohlcv, why)."""
    from bread import tiingo

    cands, why0 = tiingo.covering(st, r.symbol, alts, r.signal)
    if not cands:
        return None, None, why0
    why = "tiingo_empty"
    for i, c in enumerate(cands[:MAX_TRIES]):
        raw = px_fn(c)
        if raw is None:
            return c, None, "not_fetched"
        px = tiingo.as_ohlcv(raw)
        if px is None:
            why = "tiingo_empty"
            continue
        v = validate(px, r.insider_px, r.insider_trade)
        if v.startswith("ok"):
            return c, px, v + ("" if i == 0 and c == tiingo.norm(r.symbol) else ",alt_ticker")
        why = v
    return None, None, why


def company_symbols(ciks) -> dict[int, list[str]]:
    """Every trading symbol each company used on its Form 4 purchases (latest first), from the cached SEC data."""
    from bread.insiders import load_purchases

    b = load_purchases(verbose=False)
    b = b[b["issuer_cik"].isin(set(int(c) for c in ciks))].sort_values("filed", ascending=False)
    out: dict[int, list[str]] = {}
    for cik, sym in zip(b["issuer_cik"].astype(int), b["symbol"].fillna("")):
        lst = out.setdefault(cik, [])
        if sym and sym not in lst:
            lst.append(sym)
    return out


def load_sample() -> pd.DataFrame:
    if not SAMPLE.exists():
        raise SystemExit("Draw the sample first:  python insider_untestable.py sample")
    return pd.read_csv(SAMPLE, parse_dates=["signal", "insider_trade", "entry", "exit"])


def cmd_fetch(a) -> None:
    from bread import tiingo

    tiingo._key()
    s = load_sample()
    st = tiingo.supported_tickers()
    alts = company_symbols(s["issuer_cik"])
    rows = list(s.itertuples())[: a.limit] if a.limit else list(s.itertuples())
    pending = [r for r in rows if pick(st, r, alts.get(int(r.issuer_cik), []), tiingo.cached_prices)[2] == "not_fetched"]
    used = len(tiingo.used_this_month())
    print(f"[tiingo] {len(rows)} sampled signals, {len(pending)} still need a request; {used} of "
          f"{tiingo.MONTHLY_SYMBOLS} symbols used this month (stops at {a.budget}). One request per "
          f"{tiingo.SECONDS_PER_REQUEST}s: about {len(pending) * tiingo.SECONDS_PER_REQUEST / 3600:.1f}+ hours. "
          "Safe to stop (Ctrl+C) and rerun; it resumes.")

    def fetch(sym):
        df = tiingo.fetch_prices(sym, a.budget)
        n = 0 if df is None else len(df)
        print(f"[tiingo]   {sym}: {n:,} days" + (f" ({df.index[0].date()} to {df.index[-1].date()})" if n else ""))
        return df

    for i, r in enumerate(pending, 1):
        try:
            sym, _, why = pick(st, r, alts.get(int(r.issuer_cik), []), fetch)
        except tiingo.QuotaExceeded as e:
            print(f"[tiingo] stopping: {e}. Rerun later (hourly/daily limits) or next month (symbol limit).")
            return
        print(f"[tiingo] {i}/{len(pending)} signal {r.signal.date()} {r.symbol}: {why}")
    print("[tiingo] done. Next:  python insider_untestable.py report")


# ---------------------------------------------------------------- outcomes

def validate(px: pd.DataFrame, insider_px: float, trade: pd.Timestamp) -> str:
    """'ok' if Tiingo's raw close around the insiders' trade date is within MATCH_RATIO of their Form 4 price."""
    if not np.isfinite(insider_px) or pd.isna(trade):
        return "ok_unchecked"
    near = px.loc[trade - pd.Timedelta(days=5): trade + pd.Timedelta(days=5), "RawClose"]
    if near.empty:
        return "no_history_at_signal"
    ratio = float(near.median()) / insider_px
    return "ok" if MATCH_RATIO[0] <= ratio <= MATCH_RATIO[1] else "price_mismatch"


def outcome_lastprice(px: pd.DataFrame, bench: pd.DataFrame, signal: pd.Timestamp, hold: int,
                      cost: float) -> dict | None:
    """Like insider_test.outcome, except a name whose prices stop before the exit is booked at its LAST close
    (pre-registered for the sample) instead of -30%. None if the window isn't complete in the benchmark."""
    i0 = int(px.index.searchsorted(signal, side="right"))
    if i0 >= len(px):
        return None
    j0 = int(bench.index.searchsorted(px.index[i0]))
    jx = j0 + hold - 1
    if jx >= len(bench):
        return None
    exit_day = bench.index[jx]
    k = int(px.index.searchsorted(exit_day, side="right")) - 1
    stopped = px.index[-1] < exit_day - pd.Timedelta(days=7)
    r = float(px["Close"].iloc[k] / px["Open"].iloc[i0] - 1) - 2 * cost
    b = float(bench["Close"].iloc[jx] / bench["Open"].iloc[j0] - 1)
    return {"ret": r, "bench": b, "abn": r - b, "stopped": bool(stopped)}


def window_return(bench: pd.DataFrame, signal: pd.Timestamp, hold: int = PRIMARY) -> float:
    """IWM next-open to close of session `hold`: the benchmark an unpriced signal is measured against."""
    j0 = int(bench.index.searchsorted(signal, side="right"))
    jx = j0 + hold - 1
    return float(bench["Close"].iloc[jx] / bench["Open"].iloc[j0] - 1) if jx < len(bench) else np.nan


def price_sample(s: pd.DataFrame, bench: pd.DataFrame, st: pd.DataFrame, px_fn, shares_fn, merger_fn,
                 min_cap=50e6, max_cap=2e9, min_price=2.0, min_dollar_vol=250e3, alts: dict | None = None) -> pd.DataFrame:
    """One row per sampled signal with a status: priced (passes the same price/liquidity/cap screen as the
    testable names) / screened_out / unpriced (no symbol, not at Tiingo, mismatch...) / not_fetched."""
    rows = []
    for r in s.itertuples():
        out = {"issuer_cik": r.issuer_cik, "symbol": r.symbol, "signal": r.signal, "abn": np.nan, "ret": np.nan,
               "stopped": False, "merger": False, "cap": np.nan, "why": "", "bench": window_return(bench, r.signal)}
        sym, px, v = pick(st, r, (alts or {}).get(int(r.issuer_cik), []), px_fn)
        out["tiingo_symbol"], out["match"] = sym, v
        if v == "not_fetched":
            out.update(status="not_fetched", why="not fetched yet")
            rows.append(out)
            continue
        if px is None:
            out.update(status="unpriced", why=v)
            rows.append(out)
            continue
        sc = screen(px, r.signal)
        if sc is None or sc[0] <= min_price or sc[1] <= min_dollar_vol:
            out.update(status="screened_out", why="price/liquidity")
            rows.append(out)
            continue
        sh = shares_fn(int(r.issuer_cik), r.signal)
        cap = sh * sc[0] if np.isfinite(sh) else np.nan
        if np.isfinite(cap) and not (min_cap <= cap <= max_cap):
            out.update(status="screened_out", why="cap", cap=cap)
            rows.append(out)
            continue
        o = outcome_lastprice(px, bench, r.signal, PRIMARY, cost_for(cap) if np.isfinite(cap) else 0.005)
        if o is None:
            out.update(status="unpriced", why="no_session_after_signal")
            rows.append(out)
            continue
        out.update(status="priced", why=v + ("" if np.isfinite(cap) else ",cap_unknown"), abn=o["abn"],
                   ret=o["ret"], stopped=o["stopped"], cap=cap,
                   merger=bool(merger_fn(int(r.issuer_cik), r.entry, r.exit)) if o["stopped"] else False)
        out["bench"] = o["bench"]
        rows.append(out)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- combine

UNPRICED_RULES = {"zero": "like IWM minus costs (the reading)", "delist30": "-30% raw minus costs",
                  "testable": "at the testable names' mean", "exclude": "left out (like the priced ones)"}


def mixture(tst: pd.DataFrame, samp: pd.DataFrame, n_untestable: int, unpriced: str = "zero",
            stopped_nomerger_ret: float | None = None) -> dict:
    """Universe mean = testable mean and sampled-untestable mean, weighted by each group's estimated size in the
    screened universe: testable n_T; untestable N_U x p_pass (share of the priced sample that passes the screen).
    Sample names Tiingo can't price are assumed to pass the screen at the same rate p_pass and are booked by
    `unpriced` (pre-registered reading: 'zero' = abnormal 0 before costs, i.e. IWM minus 1% round trip; bounds
    'delist30', 'testable', 'exclude'). Sensitivity: stopped names without merger documents re-booked at raw
    `stopped_nomerger_ret` minus costs."""
    t = tst[f"abn_{PRIMARY}"].dropna()
    pr = samp[samp["status"] == "priced"].copy()
    if stopped_nomerger_ret is not None and len(pr):
        m = pr["stopped"] & ~pr["merger"]
        cost = pr.loc[m, "cap"].map(lambda c: cost_for(c) if np.isfinite(c) else 0.005)
        pr.loc[m, "abn"] = stopped_nomerger_ret - 2 * cost - pr.loc[m, "bench"]
    n_pr, n_scr = len(pr), int((samp["status"] == "screened_out").sum())
    p_pass = n_pr / (n_pr + n_scr) if n_pr + n_scr else np.nan
    up = samp[samp["status"] == "unpriced"]
    if unpriced == "zero":
        u_abn = pd.Series(-0.01, index=up.index)
    elif unpriced == "delist30":
        u_abn = -0.31 - up["bench"]
    elif unpriced == "testable":
        u_abn = pd.Series(float(t.mean()), index=up.index)
    else:
        u_abn = pd.Series(dtype=float)
    u_abn = u_abn.dropna()
    w_unp = len(u_abn) * (p_pass if np.isfinite(p_pass) else 0)          # unpriced names expected in the universe
    denom = n_pr + w_unp
    mean_u = float((pr["abn"].sum() + p_pass * u_abn.sum()) / denom) if denom and n_pr else np.nan
    w_u = n_untestable * p_pass / (len(t) + n_untestable * p_pass) if np.isfinite(p_pass) else np.nan
    mean = (1 - w_u) * float(t.mean()) + w_u * mean_u
    return {"mean": mean, "mean_t": float(t.mean()), "mean_u": mean_u, "n_t": len(t), "n_u": n_pr,
            "p_pass": p_pass, "w_u": w_u,
            "breakeven_u": (0.02 - (1 - w_u) * float(t.mean())) / w_u if w_u else np.nan}


def bootstrap(tst: pd.DataFrame, samp: pd.DataFrame, n_untestable: int, b: int = BOOT, seed: int = SEED,
              **kw) -> dict:
    """Testable names resampled by calendar month (overlapping holds move together), the sample resampled within
    signal-year strata. Returns SE, t = mean / SE, and the 95% interval of the combined mean."""
    rng = np.random.default_rng(seed)
    t = tst.dropna(subset=[f"abn_{PRIMARY}"])
    months = t.groupby(t["signal"].dt.to_period("M")).indices
    keys = list(months)
    strata = samp.groupby(samp["signal"].dt.year).indices
    est = mixture(t, samp, n_untestable, **kw)["mean"]
    draws = []
    for _ in range(b):
        ti = np.concatenate([months[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
        si = np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in strata.values()])
        draws.append(mixture(t.iloc[ti], samp.iloc[si], n_untestable, **kw)["mean"])
    d = np.array(draws, dtype=float)
    d = d[np.isfinite(d)]
    se = float(d.std(ddof=1)) if len(d) > 1 else np.nan
    return {"mean": est, "se": se, "t": est / se if se else np.nan,
            "lo": float(np.percentile(d, 2.5)) if len(d) else np.nan,
            "hi": float(np.percentile(d, 97.5)) if len(d) else np.nan}


def cmd_report(a) -> None:
    from bread import tiingo
    from bread.insiders import classify_untestable, filing_history, shares_at, shares_history
    from insider_test import prepare

    s = load_sample()
    meta = json.loads(META.read_text())
    P = prepare(report_only=True)
    ev, iwm = P["ev"], P["iwm"]
    ins = ev[(ev["signal"] >= START) & (ev["signal"] < SPLIT) & ev[f"abn_{PRIMARY}"].notna()]
    tst = ins[~ins["untestable"].astype(bool)]
    n_u = int(ins["untestable"].astype(bool).sum())

    def shares_fn(cik, when):
        try:
            return shares_at(shares_history(cik), when)
        except Exception:
            return float("nan")

    def merger_fn(cik, entry, exit_):
        try:
            return classify_untestable(filing_history(cik), entry, exit_)[1]
        except Exception:
            return False

    samp = price_sample(s, iwm, tiingo.supported_tickers(), tiingo.cached_prices, shares_fn, merger_fn,
                        alts=company_symbols(s["issuer_cik"]))
    c = samp["status"].value_counts()
    print(f"\n=== Untestable sample (seed {meta['seed']}): {len(samp)} of {meta['population']:,} in-sample untestable "
          f"signals; {n_u:,} untestable and {len(tst):,} testable completed events now ===")
    print("  status: " + ", ".join(f"{k} {v}" for k, v in c.items()))
    why = samp.loc[samp["status"] == "unpriced", "why"].value_counts()
    if len(why):
        print("  unpriced because: " + ", ".join(f"{k} {v}" for k, v in why.items()))
    nomatch = samp["why"].isin(["no_symbol", "not_listed", "dates_dont_cover", "ambiguous"])
    asked = samp[(samp["status"] != "not_fetched") & ~nomatch]
    good = (asked["status"] != "unpriced").mean() if len(asked) else float("nan")
    print(f"  Tiingo lists a matching symbol for {1 - nomatch.mean():.0%} of the sample "
          f"({int(samp['match'].fillna('').str.contains('alt_ticker').sum())} priced under a later/final ticker "
          "such as a Q suffix). "
          f"Of the {len(asked)} fetched so "
          f"far, {good:.0%} returned prices that match the insiders' Form 4 price (smoke-test bar: 6 of 10).")
    if c.get("not_fetched", 0):
        print(f"  {c['not_fetched']} still to fetch; the combined estimate prints once everything is fetched.")
        return
    pr = samp[samp["status"] == "priced"]
    if pr.empty:
        print("  Nothing priced yet.")
        return
    unp = c.get("unpriced", 0) / max(len(samp), 1)
    print(f"  Priced and in the universe: {len(pr)}; mean 63-day abnormal vs IWM {pr['abn'].mean():+.2%} "
          f"(median {pr['abn'].median():+.2%}); prices stopped inside the hold {int(pr['stopped'].sum())} "
          f"({int((pr['stopped'] & pr['merger']).sum())} with merger documents), booked at their last close.")
    base = mixture(tst, samp, n_u)
    bs = bootstrap(tst, samp, n_u)
    print(f"\nCombined estimate (testable weight {1 - base['w_u']:.0%}, untestable {base['w_u']:.0%} after the screen pass "
          f"rate {base['p_pass']:.0%}):")
    print(f"  mean 63-day abnormal {bs['mean']:+.2%}  (95% bootstrap interval {bs['lo']:+.2%} to {bs['hi']:+.2%}),  "
          f"t {bs['t']:.2f}")
    print(f"  untestable sample mean {base['mean_u']:+.2%} vs the {base['breakeven_u']:+.2%} it needs for the combined "
          "mean to clear 2%")
    w0 = n_u / (n_u + len(tst))
    unscr = w0 * base["mean_u"] + (1 - w0) * base["mean_t"]
    print(f"  (raw {1 - w0:.0%}/{w0:.0%} weighting, as if every untestable name passed the screen: {unscr:+.2%})")
    print("Bounds: unpriced sample names booked (combined mean | untestable mean):")
    for rule, label in UNPRICED_RULES.items():
        mm = mixture(tst, samp, n_u, unpriced=rule)
        print(f"  {label:<40} {mm['mean']:+.2%} | {mm['mean_u']:+.2%}")
    print("Sensitivity (combined mean):")
    for label, kw in (("stopped names without merger documents at -100%", {"stopped_nomerger_ret": -1.0}),):
        print(f"  {label:<50} {mixture(tst, samp, n_u, **kw)['mean']:+.2%}")
    print("\n=== Pre-registered reading (in-sample estimate; the verdict is the 2018+ holdout) ===")
    if unp > MAX_UNPRICED:
        print(f"  INCONCLUSIVE: {unp:.0%} of the sample couldn't be priced (limit {MAX_UNPRICED:.0%}).")
    ok_m, ok_t = bs["mean"] > 0.02, bs["t"] > 2
    print(f"  {'PASS' if ok_m else 'fail'}  combined mean 63-day abnormal > 2%")
    print(f"  {'PASS' if ok_t else 'fail'}  t (bootstrap) > 2")
    samp.to_csv(RESULTS / "insider_untestable_priced.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sample")
    p.add_argument("--n", type=int, default=N_SAMPLE)
    p.add_argument("--redraw", action="store_true")
    p = sub.add_parser("fetch")
    p.add_argument("--limit", type=int, default=0, help="only the first N matched symbols (smoke test: 10)")
    p.add_argument("--budget", type=int, default=BUDGET, help="max unique symbols this month (Tiingo free: 500)")
    sub.add_parser("report")
    a = ap.parse_args()
    if a.cmd != "fetch" and not os.environ.get("SEC_USER_AGENT"):
        raise SystemExit('Set SEC_USER_AGENT first:  $env:SEC_USER_AGENT = "bread-quant YOUR-EMAIL-HERE"')
    {"sample": cmd_sample, "fetch": cmd_fetch, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
