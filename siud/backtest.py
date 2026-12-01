"""Value-weighted, overlapping-cohort (Jegadeesh-Titman) backtest of the flagged stocks against the
value-weighted universe, after size x era trading costs.

Universe at formation month t: shrcd 10/11, exchcd 1-3, |prc| >= $5, not micro, me > 0, a
next-month return exists and not delisted at t. Each month a cohort is formed (flagged names VW
long, universe VW short; flat if either leg has < 10 names) and held K = 3 months buy-and-hold;
the book is the average of the K live cohorts. Costs (one-way, bp) by NYSE size quintile and era:
"""
from __future__ import annotations

import numpy as np
import pandas as pd

COST_BP = {5: (15, 10, 5), 4: (25, 15, 8), 3: (40, 25, 12), 2: (60, 40, 20), 1: (100, 60, 30)}   # 1963-92, 1993-2000, 2001+
HOLD = 3
MIN_LEG = 10


class Book:
    def __init__(self, p: pd.DataFrame):
        p = p.copy()
        p["date"] = pd.to_datetime(p["date"])
        self.dates = pd.DatetimeIndex(np.sort(p["date"].unique()))
        if len(pd.date_range(self.dates[0], self.dates[-1], freq="ME")) != len(self.dates):
            raise ValueError("panel months are not contiguous")
        self.permnos = np.sort(p["permno"].unique()).astype(np.int64)
        ti, ji = self.dates.get_indexer(p["date"]), np.searchsorted(self.permnos, p["permno"].to_numpy())
        self.T, self.N = len(self.dates), len(self.permnos)

        def wide(col, fill=np.nan, boolean=False):
            a = np.full((self.T, self.N), fill, dtype=bool if boolean else float)
            v = p[col].astype("boolean").fillna(False).to_numpy(bool) if boolean else pd.to_numeric(p[col], errors="coerce").to_numpy(float)
            a[ti, ji] = v
            return a
        self.R, self.me, me_firm = wide("ret_next"), wide("me"), wide("me_firm")
        nyse, micro, delisted = wide("nyse", False, True), wide("micro", True, True), wide("delisted", False, True)
        shrcd, exchcd, prc = wide("shrcd"), wide("exchcd"), wide("prc")
        row = np.zeros((self.T, self.N), bool)
        row[ti, ji] = True
        self.U = (row & np.isin(shrcd, [10, 11]) & np.isin(exchcd, [1, 2, 3]) & (np.abs(prc) >= 5) & ~micro
                  & (self.me > 0) & np.isfinite(self.R) & ~delisted)
        q = np.full((self.T, self.N), np.nan)
        for t in range(self.T):
            ref = me_firm[t, self.U[t] & nyse[t] & np.isfinite(me_firm[t])]
            if ref.size >= 5:
                ok = np.isfinite(me_firm[t])
                q[t, ok] = 1 + np.searchsorted(np.percentile(ref, [20, 40, 60, 80]), me_firm[t, ok], side="right")
        q = pd.DataFrame(q).ffill().fillna(1).to_numpy().astype(int)
        y = self.dates.year
        era = np.select([y <= 1992, y <= 2000], [0, 1], 2)
        tab = np.array([COST_BP[k] for k in range(1, 6)], float)
        self.C = tab[np.clip(q, 1, 5) - 1, np.broadcast_to(era[:, None], q.shape)] / 1e4

    def to_wide(self, s: pd.Series) -> np.ndarray:
        s = s[np.isfinite(s.to_numpy(float))]
        perm = s.index.get_level_values(0).to_numpy(np.int64)
        ti = self.dates.get_indexer(pd.to_datetime(s.index.get_level_values(1)))
        ji = np.clip(np.searchsorted(self.permnos, perm), 0, self.N - 1)
        ok = (ti >= 0) & (self.permnos[ji] == perm)
        a = np.full((self.T, self.N), np.nan)
        a[ti[ok], ji[ok]] = s.to_numpy(float)[ok]
        return a


def run(S: np.ndarray, book: Book, first: str, last: str, hold: int = HOLD) -> pd.DataFrame:
    """Monthly gross / cost / net (flagged minus universe) for formation months first..last."""
    f, l = book.dates.get_loc(pd.Timestamp(first) + pd.offsets.MonthEnd(0)), book.dates.get_loc(pd.Timestamp(last) + pd.offsets.MonthEnd(0))
    R = book.R
    T, N = R.shape
    LR = np.where(np.isfinite(R), np.log1p(np.where(np.isfinite(R), R, 0.0)), 0.0)
    CL = np.vstack([np.zeros(N), np.cumsum(LR, axis=0)])
    CN = np.vstack([np.zeros(N, int), np.cumsum(~np.isfinite(R), axis=0)])
    cohorts = {}
    for s0 in range(max(0, f - hold + 1), l + 1):
        u = book.U[s0]
        flag, uni = np.flatnonzero(u & np.isfinite(S[s0]) & (S[s0] > 0)), np.flatnonzero(u)
        if flag.size >= MIN_LEG and uni.size >= MIN_LEG:
            vw = lambda idx: book.me[s0, idx] / book.me[s0, idx].sum()      # noqa: E731
            cohorts[s0] = ((flag, vw(flag), 1.0), (uni, vw(uni), -1.0))
    rows, drift = [], np.zeros(N)
    for t in range(f, l + 1):
        w = np.zeros(N)
        for s0 in range(t - hold + 1, t + 1):
            c = cohorts.get(s0)
            if c is None:
                continue
            part = np.zeros(N)
            for idx, w0, sign in c:
                alive = (CN[t + 1, idx] - CN[s0, idx]) == 0
                g = w0 * np.exp(CL[t, idx] - CL[s0, idx]) * alive
                if g.sum() <= 0:
                    part = None
                    break
                part[idx] += sign * g / g.sum()
            if part is not None:
                w += part / hold
        r = np.where(np.isfinite(R[t]), R[t], 0.0)
        dw = np.abs(w - drift)
        gross, cost = float(w @ r), float(book.C[t] @ dw)
        rows.append({"month": (book.dates[t] + pd.offsets.MonthEnd(1)).to_period("M"), "gross": gross, "cost": cost,
                     "net": gross - cost, "turnover": float(dw.sum()), "n_flagged": int((book.U[t] & np.isfinite(S[t]) & (S[t] > 0)).sum())})
        drift = w * (1 + r) / (1 + gross) if (1 + gross) != 0 else np.zeros(N)
    return pd.DataFrame(rows).set_index("month")


def sharpe(x) -> float:
    x = np.asarray(x, float)
    return float(x.mean() / x.std(ddof=1) * np.sqrt(12))


def nw_t(x, lags: int = 3) -> float:
    x = np.asarray(x, float)
    u = x - x.mean()
    v = u @ u
    for l in range(1, lags + 1):
        v += 2 * (1 - l / (lags + 1)) * (u[l:] @ u[:-l])
    return float(x.mean() / (np.sqrt(v) / len(x)))
