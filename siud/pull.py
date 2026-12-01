"""WRDS queries. Needs your own WRDS account (`pip install wrds`); nothing here ships data.

    import wrds; db = wrds.Connection(); raw = pull(db)

Legacy CRSP (SIZ: crsp.msf / msenames / msedelist) ends 2024-12. Months after that need the
CIZ files (crsp.msf_v2), which this version does not read.
"""
from __future__ import annotations

import pandas as pd

MSF_SQL = """
    select a.permno, a.permco, a.date, a.ret, a.prc, a.shrout, b.shrcd, b.exchcd
    from crsp.msf as a
    left join crsp.msenames as b
      on a.permno = b.permno and b.namedt <= a.date and a.date <= b.nameendt
    where a.date between '{start}' and '{end}'
"""
DELIST_SQL = "select permno, dlstdt, dlret, dlstcd from crsp.msedelist where dlstdt between '{start}' and '{end}'"
FUNDQ_SQL = """
    select gvkey, datadate, fyearq, fqtr, rdq, saleq, invtq
    from comp.fundq
    where indfmt = 'INDL' and datafmt = 'STD' and popsrc = 'D' and consol = 'C'
      and datadate between '{start}' and '{end}'
"""
LINK_SQL = """
    select gvkey, lpermno as permno, linktype, linkprim, linkdt, linkenddt
    from crsp.ccmxpf_linktable
    where linktype in ('LU', 'LC') and linkprim in ('P', 'C') and lpermno is not null
"""


def pull(db, crsp_start="1963-01-01", fundq_start="1960-01-01", end="2024-12-31") -> dict:
    """Raw tables for `panel.build_panel` and `signal.quarterly_records`."""
    q = lambda sql, **kw: db.raw_sql(sql.format(**kw))          # noqa: E731
    out = {
        "msf": q(MSF_SQL, start=crsp_start, end=end),
        "delist": q(DELIST_SQL, start=crsp_start, end=end),
        "fundq": q(FUNDQ_SQL, start=fundq_start, end=end),
        "links": q(LINK_SQL),
    }
    for k, cols in {"msf": ["date"], "delist": ["dlstdt"], "fundq": ["datadate", "rdq"], "links": ["linkdt", "linkenddt"]}.items():
        for c in cols:
            out[k][c] = pd.to_datetime(out[k][c])
    return out
