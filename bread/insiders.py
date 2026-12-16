"""SEC Insider Transactions Data Sets (Forms 3/4/5 bulk, 2006 Q1 on) and XBRL shares outstanding.

Needs SEC_USER_AGENT (same as bread/earnings.py). Cached under data_cache/insiders/:
  raw/<q>_form345.zip     quarterly bulk files (~10-60 MB each, ~3 GB for 2006-2026)
  buys_<q>.csv            parsed open-market purchases for that quarter
  shares/<cik>.csv        shares-outstanding history from SEC companyfacts
"""
from __future__ import annotations

import io
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from bread.data import CACHE_DIR
from bread.earnings import _get_json, _user_agent

DIR = CACHE_DIR / "insiders"
BASES = [
    "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{q}_form345.zip",
    "https://www.sec.gov/files/datastandardsinnovation/data/insider-transactions-data-sets/{q}_form345.zip",
]
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
DATE_FMT = "%d-%b-%Y"
BUY_COLS = ["accession", "trans_sk", "filed", "doc_type", "issuer_cik", "symbol", "owner_cik", "rel",
            "trade_date", "shares", "price", "value"]


def quarters(start_year: int = 2006, today: date | None = None) -> list[str]:
    today = today or date.today()
    out = []
    for y in range(start_year, today.year + 1):
        for q in range(1, 5):
            if (y, q) < (today.year, (today.month - 1) // 3 + 1):     # current quarter isn't published yet
                out.append(f"{y}q{q}")
    return out


def download_quarter(q: str, refresh: bool = False) -> Path | None:
    import requests

    path = DIR / "raw" / f"{q}_form345.zip"
    if path.exists() and not refresh:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    for base in BASES:
        r = requests.get(base.format(q=q), headers={"User-Agent": _user_agent()}, timeout=300)
        if r.status_code == 200 and r.content[:2] == b"PK":
            path.write_bytes(r.content)
            return path
    return None          # not published (yet) under either address


def _read(z: zipfile.ZipFile, name: str, cols: list[str]) -> pd.DataFrame:
    member = next(n for n in z.namelist() if n.upper().endswith(name))
    with z.open(member) as f:
        return pd.read_csv(io.TextIOWrapper(f, encoding="utf-8", errors="replace"), sep="\t", dtype=str,
                           usecols=lambda c: c in cols, quoting=3, on_bad_lines="skip")


def parse_quarter(zip_path: Path) -> pd.DataFrame:
    """Open-market purchases (code P, acquired, non-derivative) from original Forms 4/5, one row per
    (transaction, reporting owner). Filings with any 10%-owner reporting owner are dropped entirely."""
    with zipfile.ZipFile(zip_path) as z:
        sub = _read(z, "SUBMISSION.TSV", ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK",
                                          "ISSUERTRADINGSYMBOL"])
        own = _read(z, "REPORTINGOWNER.TSV", ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP"])
        tr = _read(z, "NONDERIV_TRANS.TSV", ["ACCESSION_NUMBER", "NONDERIV_TRANS_SK", "TRANS_DATE", "TRANS_CODE",
                                            "TRANS_SHARES", "TRANS_PRICEPERSHARE", "TRANS_ACQUIRED_DISP_CD"])
    sub = sub[sub["DOCUMENT_TYPE"].isin(["4", "5"])]
    tr = tr[(tr["TRANS_CODE"] == "P") & (tr["TRANS_ACQUIRED_DISP_CD"] == "A")]
    rel = own["RPTOWNER_RELATIONSHIP"].fillna("").str.upper()
    tenpct = set(own.loc[rel.str.contains("TENPERCENT"), "ACCESSION_NUMBER"])
    own = own[rel.str.contains("OFFICER|DIRECTOR") & ~own["ACCESSION_NUMBER"].isin(tenpct)]
    df = tr.merge(sub, on="ACCESSION_NUMBER").merge(own, on="ACCESSION_NUMBER")
    out = pd.DataFrame({
        "accession": df["ACCESSION_NUMBER"],
        "trans_sk": df["NONDERIV_TRANS_SK"],
        "filed": pd.to_datetime(df["FILING_DATE"], format=DATE_FMT, errors="coerce"),
        "doc_type": df["DOCUMENT_TYPE"],
        "issuer_cik": pd.to_numeric(df["ISSUERCIK"], errors="coerce"),
        "symbol": df["ISSUERTRADINGSYMBOL"].fillna("").str.upper().str.strip(),
        "owner_cik": pd.to_numeric(df["RPTOWNERCIK"], errors="coerce"),
        "rel": df["RPTOWNER_RELATIONSHIP"],
        "trade_date": pd.to_datetime(df["TRANS_DATE"], format=DATE_FMT, errors="coerce"),
        "shares": pd.to_numeric(df["TRANS_SHARES"], errors="coerce"),
        "price": pd.to_numeric(df["TRANS_PRICEPERSHARE"], errors="coerce"),
    })
    out["value"] = out["shares"] * out["price"]
    out = out.dropna(subset=["filed", "issuer_cik", "owner_cik", "trade_date", "value"])
    out = out[(out["value"] > 0) & (out["trade_date"] <= out["filed"])]
    return out[BUY_COLS].reset_index(drop=True)


def load_purchases(refresh: bool = False, verbose: bool = True) -> pd.DataFrame:
    qs = quarters()
    parts = []
    for i, q in enumerate(qs):
        cache = DIR / f"buys_{q}.csv"
        if cache.exists() and not refresh:
            parts.append(pd.read_csv(cache, parse_dates=["filed", "trade_date"]))
            continue
        if verbose:
            print(f"[insiders] {q} ({i + 1}/{len(qs)}): downloading SEC bulk file...")
        zp = download_quarter(q)
        if zp is None:
            if verbose:
                print(f"[insiders] {q}: not published, skipping")
            continue
        df = parse_quarter(zp)
        DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache, index=False)
        parts.append(df)
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=BUY_COLS)
    # The same transaction can show up again in a later quarter's file: keep the first.
    return out.drop_duplicates(["accession", "trans_sk", "owner_cik"]).reset_index(drop=True)


# ---------------------------------------------------------------- shares outstanding (XBRL)

def shares_history(cik: int, refresh: bool = False) -> pd.DataFrame:
    """Columns filed, shares: dei EntityCommonStockSharesOutstanding (cover page), else
    us-gaap CommonStockSharesOutstanding. Empty before a company's first XBRL filing (~2009-2011)."""
    path = DIR / "shares" / f"{int(cik)}.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, parse_dates=["filed"])
    facts = _get_json(FACTS_URL.format(cik=int(cik))).get("facts", {})
    rows = []
    for ns, tag in (("dei", "EntityCommonStockSharesOutstanding"), ("us-gaap", "CommonStockSharesOutstanding")):
        for unit in facts.get(ns, {}).get(tag, {}).get("units", {}).values():
            rows += [(u.get("filed"), u.get("val")) for u in unit]
        if rows:
            break
    df = pd.DataFrame(rows, columns=["filed", "shares"])
    df["filed"] = pd.to_datetime(df["filed"], errors="coerce")
    df["shares"] = pd.to_numeric(df["shares"], errors="coerce")
    df = df.dropna()
    df = df[df["shares"] > 0].groupby("filed", as_index=False)["shares"].max().sort_values("filed")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def shares_at(hist: pd.DataFrame, when: pd.Timestamp, forward_years: int = 3) -> float:
    """Latest figure filed on or before `when`; else the earliest filed within `forward_years` after; else NaN."""
    if hist is None or hist.empty:
        return float("nan")
    before = hist[hist["filed"] <= when]
    if len(before):
        return float(before["shares"].iloc[-1])
    after = hist[(hist["filed"] > when) & (hist["filed"] <= when + pd.DateOffset(years=forward_years))]
    return float(after["shares"].iloc[0]) if len(after) else float("nan")


# ---------------------------------------------------------------- filing history (dating untestable signals)

FILINGS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
FILINGS_PAGE_URL = "https://data.sec.gov/submissions/{name}"
PERIODIC = {"10-K", "10-K405", "10-KSB", "10-KSB40", "10-KT", "10-Q", "10-QSB", "10-QT", "20-F", "40-F"}
DEREG = {"15-12B", "15-12G", "15-15D", "15F-12B", "15F-12G", "15F-15D", "25", "25-NSE"}
MERGER = {"DEFM14A", "DEFM14C", "PREM14A", "PREM14C", "SC 14D9", "SC TO-T", "SC 13E3"}
MERGER_8K_ITEMS = {"2.01", "5.01"}       # completion of acquisition / change in control
FILING_COLS = ["form", "filed", "items"]
NEXT_REPORT_DAYS = 100                   # a reporting company files at least every ~3 months (10-Q/10-K deadlines)


def _keep_filings(block: dict) -> pd.DataFrame:
    if not block or "form" not in block:
        return pd.DataFrame(columns=FILING_COLS)
    n = len(block["form"])
    df = pd.DataFrame({"form": block["form"], "filed": block.get("filingDate", [None] * n),
                       "items": block.get("items", [""] * n)})
    is8k = (df["form"] == "8-K") & df["items"].fillna("").str.contains("2.01|5.01", regex=True)
    return df[df["form"].isin(PERIODIC | DEREG | MERGER) | is8k]


def filing_history(cik: int, refresh: bool = False) -> pd.DataFrame:
    """Periodic reports, deregistrations (Forms 15/25), merger documents and 8-K Items 2.01/5.01 for one CIK,
    from EDGAR's submissions API (all pages). Cached as data_cache/insiders/filings/<cik>.csv."""
    from bread.earnings import _get_json

    path = DIR / "filings" / f"{int(cik)}.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, parse_dates=["filed"], dtype={"items": str})
    sub = _get_json(FILINGS_URL.format(cik=int(cik)))
    filings = sub.get("filings", {})
    parts = [_keep_filings(filings.get("recent", {}))]
    for f in filings.get("files", []):
        parts.append(_keep_filings(_get_json(FILINGS_PAGE_URL.format(name=f["name"]))))
    df = pd.concat(parts, ignore_index=True)
    df["filed"] = pd.to_datetime(df["filed"], errors="coerce")
    df = df.dropna(subset=["filed"]).drop_duplicates().sort_values("filed").reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def classify_untestable(hist: pd.DataFrame | None, entry: pd.Timestamp, exit_: pd.Timestamp) -> tuple[str, bool]:
    """Status of an unpriceable signal over its hold [entry, exit_] from SEC filings alone (pre-registered,
    FINDINGS 2026-12-15 'filing-history dating'):
      'alive'   - a periodic report was filed after exit_, or the estimated end date is after exit_  -> missing data
      'gone'    - estimated end date falls inside the hold                                           -> -30% (spec)
      'unknown' - no periodic reports at all, or reporting had already stopped before entry          -> missing data
    End date = first Form 15/25 filed on or after the last periodic report (minus 30 days), else last periodic
    report + 100 days (the next one never came). A Form 25 followed by more periodic reports is an exchange
    switch, not an end: only periodic reports after exit_ decide 'alive'.
    Second value: merger flag (merger proxy / tender documents within a year before the end, or an 8-K Item
    2.01/5.01 within 30 days of it); disclosure only."""
    if hist is None or hist.empty:
        return "unknown", False
    per = hist.loc[hist["form"].isin(PERIODIC), "filed"]
    if per.empty:
        return "unknown", False
    last_p = per.max()
    if last_p > exit_:
        return "alive", False
    dereg = hist.loc[hist["form"].isin(DEREG) & (hist["filed"] >= last_p - pd.Timedelta(days=30)), "filed"]
    end = dereg.min() if len(dereg) else last_p + pd.Timedelta(days=NEXT_REPORT_DAYS)
    if end < entry:
        return "unknown", False
    if end > exit_:
        return "alive", False
    m_docs = hist[hist["form"].isin(MERGER) & (hist["filed"] >= end - pd.Timedelta(days=365))
                  & (hist["filed"] <= end + pd.Timedelta(days=30))]
    items = hist[(hist["form"] == "8-K") & ((hist["filed"] - end).abs() <= pd.Timedelta(days=30))]["items"]
    m_8k = items.fillna("").str.split(",").apply(lambda xs: bool(MERGER_8K_ITEMS & {x.strip() for x in xs})).any()
    return "gone", bool(len(m_docs) or m_8k)
