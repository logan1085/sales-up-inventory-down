"""Synthetic checks: no WRDS data needed."""
import numpy as np
import pandas as pd

from siud import backtest as BT, panel as PN, signal as SG


def _fundq(sales, inv, gvkey="1", start="2010-03-31", rdq_lag=30, skip=()):
    rows = []
    for i, (s, v) in enumerate(zip(sales, inv)):
        if i in skip:
            continue
        dd = pd.Timestamp(start) + pd.offsets.QuarterEnd(i)
        rows.append({"gvkey": gvkey, "datadate": dd, "fyearq": dd.year, "fqtr": dd.quarter,
                     "rdq": dd + pd.Timedelta(days=rdq_lag), "saleq": s, "invtq": v})
    return pd.DataFrame(rows)


LINKS = pd.DataFrame({"gvkey": ["1"], "permno": [10001], "linktype": ["LU"], "linkprim": ["P"],
                      "linkdt": [pd.Timestamp("1990-01-01")], "linkenddt": [pd.NaT]})


def _flag_at(fq, t):
    rec = SG.quarterly_records(fq, LINKS, "2030-12-31")
    return SG.flags(rec, pd.DataFrame({"permno": [10001], "date": [pd.Timestamp(t)]})).iloc[0]


def test_flag_sales_up_inventory_down():
    rng = np.random.default_rng(0)
    sales = list(100 + rng.normal(0, 5, 16))
    inv = [50.0] * 16
    sales[15], inv[15], inv[11] = sales[11] + 20, 40.0, 50.0          # last quarter: sales up, inventory down y/y
    fq = _fundq(sales, inv)
    last = fq["rdq"].iloc[-1] + pd.Timedelta(days=1)
    t = last + pd.offsets.MonthEnd(0)
    assert _flag_at(fq, t) == 1.0
    fq2 = fq.copy(); fq2.loc[fq2.index[-1], "invtq"] = 60.0          # inventory up -> not flagged
    assert _flag_at(fq2, t) == 0.0


def test_stale_after_92_days_and_needs_history():
    rng = np.random.default_rng(1)
    sales, inv = list(100 + rng.normal(0, 5, 16)), [50.0] * 16
    sales[15], inv[15] = sales[11] + 20, 40.0
    fq = _fundq(sales, inv)
    avail = fq["rdq"].iloc[-1] + pd.Timedelta(days=1)
    assert np.isnan(_flag_at(fq, avail + pd.Timedelta(days=93) + pd.offsets.MonthEnd(0)))
    short = _fundq(sales[-8:], inv[-8:], start="2012-03-31")             # < 6 seasonal differences
    assert np.isnan(_flag_at(short, short["rdq"].iloc[-1] + pd.Timedelta(days=1) + pd.offsets.MonthEnd(0)))


def test_lags_use_fiscal_quarter_not_row():
    rng = np.random.default_rng(2)
    sales, inv = list(100 + rng.normal(0, 5, 16)), [50.0] * 16
    sales[15], inv[15] = sales[11] + 20, 40.0
    fq = _fundq(sales, inv, skip=(11,))                                  # year-ago quarter missing
    t = fq["rdq"].iloc[-1] + pd.Timedelta(days=1) + pd.offsets.MonthEnd(0)
    assert np.isnan(_flag_at(fq, t))


def test_delisting_return_and_shumway():
    msf = pd.DataFrame({"permno": [1, 1], "permco": [1, 1], "date": pd.to_datetime(["2020-01-31", "2020-02-28"]),
                        "ret": [0.1, 0.0], "prc": [10.0, 10.0], "shrout": [1000, 1000], "shrcd": [10, 10], "exchcd": [1, 1]})
    dl = pd.DataFrame({"permno": [1], "dlstdt": [pd.Timestamp("2020-03-15")], "dlret": [np.nan], "dlstcd": [550]})
    p = PN.build_panel(msf, dl, "2020-01-31", "2020-12-31")
    assert np.isclose(p.loc[p["date"] == "2020-02-29", "ret_next"].iloc[0], -0.30)


def _toy_book(T=6, N=30, r_flag=0.02, r_rest=0.01):
    dates = pd.date_range("2005-01-31", periods=T, freq="ME")
    rows = []
    for t, d in enumerate(dates):
        for j in range(N):
            rows.append({"permno": j + 1, "date": d, "shrcd": 10, "exchcd": 1, "prc": 20.0, "me": 100.0, "me_firm": 100.0,
                         "ret_next": r_flag if j < 15 else r_rest, "delisted": False, "nyse": True, "micro": False})
    return pd.DataFrame(rows)


def test_book_equal_sizes_long_minus_universe():
    p = _toy_book()
    book = BT.Book(p)
    S = np.zeros((book.T, book.N)); S[:, :15] = 1.0
    out = BT.run(S, book, "2005-03-31", "2005-05-31")
    assert np.allclose(out["gross"], 0.02 - 0.015, atol=1e-3)              # flagged 2% vs universe 1.5%
    assert (out["cost"] >= 0).all() and (out["net"] <= out["gross"]).all()


def test_stats():
    x = np.array([0.01, -0.005, 0.02, 0.0, 0.01, 0.005])
    assert np.isclose(BT.sharpe(x), x.mean() / x.std(ddof=1) * np.sqrt(12))
    assert np.isclose(BT.nw_t(x, 0), x.mean() / (np.sqrt(((x - x.mean()) ** 2).sum()) / len(x)))
