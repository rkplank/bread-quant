"""Step 0 for the industry-relative reversal (IRRX) idea: is the effect still alive after 2005?

Pre-registered in FINDINGS.md (2026-12-18) BEFORE this was ever run on real data. Read that entry first.

Why a proxy: the IRRX paper (Dai, Medhat, Novy-Marx & Rizova 2023) sorts single stocks on their last-month return
minus their industry's. Free, survivorship-free data with single-stock returns does not exist (Open Source Asset
Pricing gets single-stock returns from CRSP via WRDS, which we don't use). What IS free and survivorship-free are
CRSP-built portfolio returns from Ken French and Open Source Asset Pricing. So we split plain reversal into its
industry part and its within-industry part:

    STR(t) = alpha + b * INDREV(t) + c * MKT(t) + e(t)

STR is a reversal long-short (buy last month's losers, sell winners); INDREV is the same trade done on 49 whole
industries. Plain reversal is partly a bet against industry moves, which tend to CONTINUE for a month, and that
drags it down. alpha is the reversal return left after hedging that out: the within-industry part, i.e. IRRX.
It can't apply the paper's earnings-news filter, so if anything it understates IRRX.

Primary series: big caps only (French 2x3 size x prior-month sort, Big-Lo minus Big-Hi), because that is the
universe he could actually trade. Gates, periods and the kill rule are in FINDINGS.md; this script implements them.

Run (PowerShell, bread-quant folder, .venv active):
    pip install openassetpricing      # optional cross-check only
    python irrx_precheck.py
"""
from __future__ import annotations

import argparse
import io
import sys
import zipfile
from dataclasses import dataclass

import numpy as np
import pandas as pd

FRENCH = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FILES = {
    "six": "6_Portfolios_ME_Prior_1_0_CSV.zip",
    "strev": "F-F_ST_Reversal_Factor_CSV.zip",
    "ind49": "49_Industry_Portfolios_CSV.zip",
    "ff3": "F-F_Research_Data_Factors_CSV.zip",
}

# Pre-registered (FINDINGS.md 2026-12-18). Do not edit after the first real run.
VALID = ("1964-01", "2004-12")   # where the paper says reversal-ex-industry works; the proxy must see it here
TEST = ("2005-01", None)         # the question: alive after 2005?
RECENT = ("2015-01", None)       # decay check
MIN_ALPHA = 0.25                 # %/month gross, test period
MIN_T = 2.0
N_IND = 10                       # industries in each leg of INDREV (of 49)
NW_LAGS = 6


# ---------------------------------------------------------------- data
def parse_french_monthly(text: str) -> pd.DataFrame:
    """First monthly block of a French CSV (the value-weighted one). Index = month Period, values in %."""
    lines = text.splitlines()
    start = None
    for i, ln in enumerate(lines):
        cells = [c.strip() for c in ln.split(",")]
        if len(cells) > 1 and cells[0] == "" and any(cells[1:]):
            # header row; the next row must start with a yyyymm date
            nxt = lines[i + 1].split(",")[0].strip() if i + 1 < len(lines) else ""
            if len(nxt) == 6 and nxt.isdigit():
                start = i
                break
    if start is None:
        raise ValueError("no monthly block found")
    cols = [c.strip() for c in lines[start].split(",")[1:]]
    rows = []
    for ln in lines[start + 1:]:
        cells = [c.strip() for c in ln.split(",")]
        if not (len(cells[0]) == 6 and cells[0].isdigit()):
            break
        rows.append([cells[0]] + [float(x) if x else np.nan for x in cells[1:len(cols) + 1]])
    df = pd.DataFrame(rows, columns=["yyyymm"] + cols)
    df.index = pd.PeriodIndex(pd.to_datetime(df.pop("yyyymm"), format="%Y%m"), freq="M")
    return df.mask(df <= -99.99)  # French codes missing as -99.99 / -999


def fetch_french(name: str) -> pd.DataFrame:
    import requests
    url = FRENCH + FILES[name]
    r = requests.get(url, timeout=60, headers={"User-Agent": "bread-quant research script"})
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        member = [m for m in z.namelist() if m.lower().endswith(".csv")][0]
        return parse_french_monthly(z.read(member).decode("latin-1"))


def big_str(six: pd.DataFrame) -> pd.Series:
    """Big-cap reversal long-short: Big & low prior-month return minus Big & high."""
    up = {c: c.upper().replace(" ", "") for c in six.columns}
    lo = [c for c, u in up.items() if u.startswith("BIG") and "LO" in u]
    hi = [c for c, u in up.items() if u.startswith("BIG") and "HI" in u]
    if len(lo) == 1 and len(hi) == 1:
        return (six[lo[0]] - six[hi[0]]).rename("STR_big")
    if six.shape[1] == 6:  # French order: small lo, small mid, small hi, big lo, big mid, big hi
        return (six.iloc[:, 3] - six.iloc[:, 5]).rename("STR_big")
    raise ValueError(f"can't find Big-Lo / Big-Hi columns in {list(six.columns)}")


def industry_reversal(ind: pd.DataFrame, n: int = N_IND) -> pd.Series:
    """Month t return of: long the n industries with the LOWEST month t-1 return, short the n highest. Equal weight."""
    prior = ind.shift(1)
    out = {}
    for t in ind.index[1:]:
        p = prior.loc[t].dropna()
        r = ind.loc[t]
        p = p[r.reindex(p.index).notna()]
        if len(p) < 2 * n:
            continue
        ranked = p.sort_values()
        out[t] = r[ranked.index[:n]].mean() - r[ranked.index[-n:]].mean()
    return pd.Series(out, name="INDREV").sort_index()


# ---------------------------------------------------------------- stats
@dataclass
class Fit:
    n: int
    alpha: float
    t_alpha: float
    b_ind: float
    t_ind: float
    raw_mean: float
    t_raw: float


def nw_ols(y: np.ndarray, X: np.ndarray, lags: int = NW_LAGS):
    """OLS with Newey-West (Bartlett) standard errors. X includes the constant."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    n = len(y)
    xe = X * e[:, None]
    S = xe.T @ xe
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        G = xe[L:].T @ xe[:-L]
        S += w * (G + G.T)
    XtX_inv = np.linalg.inv(X.T @ X)
    cov = XtX_inv @ S @ XtX_inv
    return beta, np.sqrt(np.diag(cov))


def fit(df: pd.DataFrame, y: str, period) -> Fit | None:
    lo, hi = period
    d = df.loc[lo:hi, [y, "INDREV", "MKT"]].dropna()
    if len(d) < 36:
        return None
    X = np.column_stack([np.ones(len(d)), d["INDREV"], d["MKT"]])
    b, se = nw_ols(d[y].to_numpy(), X)
    m, sm = nw_ols(d[y].to_numpy(), np.ones((len(d), 1)))
    return Fit(len(d), b[0], b[0] / se[0], b[1], b[1] / se[1], m[0], m[0] / sm[0])


def verdict(valid: Fit | None, test: Fit | None, recent: Fit | None) -> tuple[str, list[str]]:
    why = []
    if valid is None or test is None or recent is None:
        return "INCONCLUSIVE", ["a period has fewer than 36 months of data"]
    if valid.t_alpha < MIN_T:
        return "INCONCLUSIVE", [f"proxy can't see the effect even in 1964-2004 (t={valid.t_alpha:.2f} < {MIN_T}); "
                                "the proxy is broken, not the anomaly. Don't build on this; don't re-tune the proxy."]
    ok = True
    if not (test.alpha >= MIN_ALPHA and test.t_alpha >= MIN_T):
        ok = False
        why.append(f"2005+ alpha {test.alpha:.2f}%/mo (t={test.t_alpha:.2f}) misses >= {MIN_ALPHA} with t >= {MIN_T}")
    if not recent.alpha > 0:
        ok = False
        why.append(f"2015+ alpha {recent.alpha:.2f}%/mo is not positive")
    return ("PASS" if ok else "FAIL"), why


# ---------------------------------------------------------------- optional cross-check
def osap_str_ls() -> pd.Series | None:
    """OSAP value-weighted STreversal decile long-short (report only, not a gate)."""
    try:
        import openassetpricing as oap
        df = oap.OpenAP().dl_port("deciles_vw", "pandas", ["STreversal"])
        df = df[df["port"].astype(str).str.upper() == "LS"]
        s = pd.Series(df["ret"].to_numpy(), index=pd.PeriodIndex(pd.to_datetime(df["date"]), freq="M"))
        return s.rename("OSAP_STR_vw").sort_index()
    except Exception as exc:  # noqa: BLE001 - optional; never blocks the verdict
        print(f"(OSAP cross-check skipped: {type(exc).__name__}: {exc})")
        return None


def build(six, strev, ind49, ff3) -> pd.DataFrame:
    df = pd.concat([big_str(six), strev.iloc[:, 0].rename("STR_all"), industry_reversal(ind49),
                    ff3.iloc[:, 0].rename("MKT")], axis=1)
    return df


def fmt(name: str, f: Fit | None) -> str:
    if f is None:
        return f"  {name:<10} (not enough data)"
    return (f"  {name:<10} n={f.n:>3}  raw {f.raw_mean:+.2f}%/mo (t={f.t_raw:+.2f})   "
            f"alpha {f.alpha:+.2f}%/mo (t={f.t_alpha:+.2f})   INDREV loading {f.b_ind:+.2f} (t={f.t_ind:+.2f})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--no-osap", action="store_true", help="skip the optional OSAP cross-check")
    a = ap.parse_args(argv)

    try:
        frames = {k: fetch_french(k) for k in FILES}
    except Exception as exc:  # noqa: BLE001
        print(f"Download failed ({exc}). Files expected at {FRENCH}: {', '.join(FILES.values())}")
        return 1
    df = build(frames["six"], frames["strev"], frames["ind49"], frames["ff3"])
    last = df.dropna().index.max()
    print(f"IRRX pre-check (proxy). Data through {last}. All returns %/month, gross of costs.\n")

    periods = {"1964-2004": VALID, "2005+": TEST, "2015+": RECENT}
    for y, label in [("STR_big", "PRIMARY: big-cap reversal, industry-hedged"),
                     ("STR_all", "report only: French ST_Rev (all sizes)")]:
        print(label)
        for pn, p in periods.items():
            print(fmt(pn, fit(df, y, p)))
        print()

    if not a.no_osap:
        s = osap_str_ls()
        if s is not None:
            d = df.join(s, how="inner")
            print("report only: OSAP STreversal value-weighted decile long-short (all sizes)")
            for pn, p in periods.items():
                print(fmt(pn, fit(d, "OSAP_STR_vw", p)))
            print(f"  (OSAP data through {s.index.max()})\n")

    v, why = verdict(*(fit(df, "STR_big", p) for p in periods.values()))
    print(f"VERDICT (pre-registered gates on the primary series): {v}")
    for w in why:
        print(f"  - {w}")
    if v == "PASS":
        print("  Next: pre-register the single-stock IRRX backtest on PIT S&P 500 with the earnings filter.")
    else:
        print("  Kill rule: IRRX is not built. No re-tuning of the proxy, periods or bar.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
