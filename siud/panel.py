"""Monthly CRSP panel: one row per (permno, month-end t) with what the backtest needs.

Universe fields follow Fama-French conventions:
  rows      common stocks (shrcd 10/11) on NYSE/AMEX/NASDAQ (exchcd 1/2/3), names in effect at t.
  ret       delisting-adjusted: (1+ret)(1+dlret)-1, dlret alone if ret is missing; missing
            performance delisting returns (dlstcd 500-599) = -30% (Shumway 1997).
  ret_next  ret of month t+1 (a delisting in t+1 with no msf row is kept as its own row; a stock
            that leaves the share-code/exchange filter in t+1 earns its unfiltered msf return).
  delisted  the delisting return falls in month t (cannot be held into t+1).
  me        |prc| x shrout / 1000 ($M), permno level; me_firm = sum over the permco's classes.
  nyse      exchcd == 1; micro = me_firm below the NYSE 20th percentile (one obs per NYSE firm).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SHUMWAY_DLRET = -0.30
MICRO_PCT = 0.20


def month_end(s) -> pd.Series:
    return (pd.to_datetime(s) + pd.offsets.MonthEnd(0)).dt.normalize()


def _merge_delisting(r: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    perf = d["dlstcd"].between(500, 599) & d["dlret"].isna()
    d.loc[perf, "dlret"] = SHUMWAY_DLRET
    d = d.dropna(subset=["dlret"])[["permno", "dlstdt", "dlret"]]
    r = r.assign(_k=r["date"].dt.to_period("M"))
    d = d.assign(_k=d["dlstdt"].dt.to_period("M")).drop_duplicates(["permno", "_k"], keep="last")
    m = r.merge(d, on=["permno", "_k"], how="outer", indicator=True)
    orphan = m["_merge"] == "right_only"
    m.loc[orphan, "date"] = m.loc[orphan, "_k"].dt.to_timestamp(how="end").dt.normalize()
    m["ret_adj"] = ((1 + m["ret"]) * (1 + m["dlret"].fillna(0)) - 1).where(m["ret"].notna(), m["dlret"])
    m["delisted"] = m["dlret"].notna()
    return m.drop(columns=["_k", "_merge"]).sort_values(["permno", "date"]).reset_index(drop=True)


def build_panel(msf: pd.DataFrame, delist: pd.DataFrame, start="1963-07-31", end="2024-12-31") -> pd.DataFrame:
    msf = msf.copy()
    msf["permno"] = msf["permno"].astype("int64")
    msf["date"] = pd.to_datetime(msf["date"])
    for c in ("permco", "ret", "prc", "shrout", "shrcd", "exchcd"):
        msf[c] = pd.to_numeric(msf[c], errors="coerce")
    msf = msf.sort_values(["permno", "date"]).drop_duplicates(["permno", "date"], keep="last")
    inf = msf["shrcd"].isin([10, 11]) & msf["exchcd"].isin([1, 2, 3])
    r = msf[inf].assign(_src=1.0)
    raw = msf[["permno", "date", "ret"]].assign(date=month_end(msf["date"])).rename(columns={"ret": "_raw"})

    d = delist.copy()
    d["permno"] = d["permno"].astype("int64")
    d["dlstdt"] = pd.to_datetime(d["dlstdt"])
    d["dlret"], d["dlstcd"] = pd.to_numeric(d["dlret"], errors="coerce"), pd.to_numeric(d["dlstcd"], errors="coerce")
    d = d[d["permno"].isin(r["permno"])]

    m = _merge_delisting(r, d)
    static = ["permco", "shrcd", "exchcd"]
    m[static] = m.groupby("permno")[static].ffill()
    m["date"] = month_end(m["date"])
    m["orphan"] = m["_src"].isna()
    m = m.drop(columns="_src").drop_duplicates(["permno", "date"], keep="first")
    m["me"] = m["prc"].abs() * m["shrout"] / 1000.0
    m.loc[~(m["me"] > 0), "me"] = np.nan
    m = m.merge(raw, on=["permno", "date"], how="outer")
    m["ret_for_next"] = m["ret_adj"].fillna(m["_raw"])
    m["orphan"] = m["orphan"].fillna(True).astype(bool)
    m["in_filter"] = m["exchcd"].notna() & ~m["orphan"]

    # ret_next: the same permno's ret_for_next in calendar month t+1
    nxt = m[["permno", "date", "ret_for_next"]].copy()
    nxt["date"] = month_end(nxt["date"] - pd.offsets.MonthEnd(1))
    m = m.drop(columns="ret_for_next").merge(nxt.rename(columns={"ret_for_next": "ret_next"}), on=["permno", "date"], how="left")

    p = m[m["in_filter"] & (m["date"] >= pd.Timestamp(start)) & (m["date"] <= pd.Timestamp(end))].copy()
    p = _size_flags(p)
    cols = ["permno", "permco", "date", "shrcd", "exchcd", "prc", "me", "me_firm", "ret_next", "delisted", "nyse", "micro"]
    return p[cols].sort_values(["date", "permno"]).reset_index(drop=True)


def _size_flags(p: pd.DataFrame) -> pd.DataFrame:
    live = p["me"].notna()
    p["me_firm"] = np.nan
    p.loc[live, "me_firm"] = p[live].groupby(["date", "permco"])["me"].transform("sum")
    p["nyse"] = p["exchcd"] == 1
    ny = p[live & p["nyse"]].sort_values("me").drop_duplicates(["date", "permco"], keep="last")
    bp = {d: np.sort(v.to_numpy()) for d, v in ny.groupby("date")["me_firm"]}
    micro = np.zeros(len(p), bool)
    rows_live = np.flatnonzero(live.to_numpy())
    mf = p["me_firm"].to_numpy()
    for d, idx in p[live].groupby("date").indices.items():
        v = bp.get(d)
        if v is None or len(v) < 20:
            continue
        rows = rows_live[idx]
        micro[rows] = mf[rows] < np.quantile(v, MICRO_PCT)
    p["micro"] = micro
    return p
