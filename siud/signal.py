"""The signal: at month-end t, flag a firm when its latest public quarter shows

    1. sales up:      SURGE = (saleq - saleq_l4) / SD > 0, where SD is the sample SD of the 8
                      previous seasonal differences saleq_lk - saleq_l(k+4), k = 1..8 (>= 6 present,
                      SD > 0). Only the sign is used; the SD requirement is an eligibility filter
                      (about three years of quarterly history).
    2. inventory down: invtq < invtq_l4 (same fiscal quarter a year earlier), invtq_l4 > 0.

`_lk` is the same permno's record whose quarter index qi = fyearq*4 + fqtr - 1 is k lower (not
k rows back). A quarter is public at rdq + 1 day, else datadate + 90 days, and counts for 92 days.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FRESH_DAYS = 92
MAX_AGE_DAYS = 275          # a quarter that ended more than 275 days before t is stale
NO_RDQ_LAG_DAYS = 90


def link(fund: pd.DataFrame, links: pd.DataFrame, date_col="datadate") -> pd.DataFrame:
    """CCM LU/LC links with primary flag P or C valid on the date; P wins over C."""
    lk = links[links["linktype"].isin(["LU", "LC"]) & links["linkprim"].isin(["P", "C"])].copy()
    lk["linkdt"], lk["linkenddt"] = pd.to_datetime(lk["linkdt"]), pd.to_datetime(lk["linkenddt"])
    m = fund.merge(lk[["gvkey", "permno", "linkprim", "linkdt", "linkenddt"]], on="gvkey", how="inner")
    m = m[(m["linkdt"] <= m[date_col]) & (m["linkenddt"].isna() | (m[date_col] <= m["linkenddt"]))]
    m = m.assign(_pri=(m["linkprim"] != "P").astype(int)).sort_values(["gvkey", date_col, "_pri"])
    return m.drop_duplicates(["gvkey", date_col], keep="first").drop(columns="_pri").reset_index(drop=True)


def quarterly_records(fundq: pd.DataFrame, links: pd.DataFrame, limit="2024-12-31") -> pd.DataFrame:
    """One record per (permno, qi) with saleq lags 1..12, invtq_l4 and the public date `avail`."""
    limit = pd.Timestamp(limit)
    fq = fundq.copy()
    fq["gvkey"] = fq["gvkey"].astype(str)
    fq["datadate"], fq["rdq"] = pd.to_datetime(fq["datadate"]), pd.to_datetime(fq["rdq"])
    for c in ("fyearq", "fqtr", "saleq", "invtq"):
        fq[c] = pd.to_numeric(fq[c], errors="coerce")
    fq = fq[fq["datadate"] <= limit].dropna(subset=["fyearq", "fqtr"])
    fq = fq.sort_values(["gvkey", "datadate"]).drop_duplicates(["gvkey", "fyearq", "fqtr"], keep="last")
    fq["qi"] = (fq["fyearq"] * 4 + fq["fqtr"] - 1).astype(int)
    rd = fq["rdq"].where(fq["rdq"] >= fq["datadate"])
    fq["avail"] = (rd + pd.Timedelta(days=1)).fillna(fq["datadate"] + pd.Timedelta(days=NO_RDQ_LAG_DAYS))
    fq = fq[(fq["avail"] <= limit) & (fq["rdq"].isna() | (fq["rdq"] <= limit))]
    r = link(fq, links)
    r["permno"] = r["permno"].astype("int64")
    r = r.sort_values(["permno", "qi", "datadate"]).drop_duplicates(["permno", "qi"], keep="last")
    base = r[["permno", "qi", "saleq", "invtq"]]
    for k in range(1, 13):
        lag = base.assign(qi=base["qi"] + k).rename(columns={"saleq": f"saleq_l{k}", "invtq": f"invtq_l{k}"})
        keep = ["permno", "qi", f"saleq_l{k}"] + ([f"invtq_l{k}"] if k == 4 else [])
        r = r.merge(lag[keep], on=["permno", "qi"], how="left")
    return r[["permno", "qi", "datadate", "avail", "saleq", *[f"saleq_l{k}" for k in range(1, 13)], "invtq", "invtq_l4"]]


def flags(rec: pd.DataFrame, rows: pd.DataFrame) -> pd.Series:
    """Flag (1.0 / 0.0, NaN = not eligible) for each (permno, date) row of `rows`."""
    sale = lambda k: rec["saleq"] if k == 0 else rec[f"saleq_l{k}"]     # noqa: E731
    past = pd.concat([sale(k) - sale(k + 4) for k in range(1, 9)], axis=1)
    sd = past.std(axis=1, ddof=1).where(past.notna().sum(axis=1) >= 6)
    rec = rec.assign(surge=(rec["saleq"] - rec["saleq_l4"]) / sd.where(sd > 0),
                     inv_l4=rec["invtq_l4"].where(rec["invtq_l4"] > 0))
    # as of t: the latest record with avail <= t
    left = pd.DataFrame({"permno": rows["permno"].to_numpy(np.int64), "date": pd.to_datetime(rows["date"]).to_numpy(),
                         "_i": np.arange(len(rows))}).sort_values("date")
    e = rec[["permno", "avail", "datadate", "surge", "invtq", "inv_l4"]].dropna(subset=["avail"]).sort_values("avail", kind="stable")
    m = pd.merge_asof(left, e, left_on="date", right_on="avail", by="permno", direction="backward").sort_values("_i")
    stale = (m["date"] - m["datadate"]).dt.days > MAX_AGE_DAYS
    age = (m["date"] - m["avail"]).dt.days
    fresh = (age >= 0) & (age <= FRESH_DAYS) & ~stale
    known = m["surge"].notna() & m["invtq"].notna() & m["inv_l4"].notna() & fresh & ~stale
    f = ((m["surge"] > 0) & (m["invtq"] < m["inv_l4"])).astype(float).where(known)
    return pd.Series(f.to_numpy(), index=pd.MultiIndex.from_arrays([left.sort_values("_i")["permno"], pd.to_datetime(rows["date"]).to_numpy()], names=["permno", "date"]))
