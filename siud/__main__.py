"""Pull from WRDS, build the panel and signal, and report the backtest.

    python -m siud                       # prompts for your WRDS login (Duo if enabled)
    python -m siud --cache data/raw.pkl  # reuse a previous pull

Writes monthly results to results/ (derived from licensed data: keep them private).
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import pandas as pd

from . import backtest as BT, panel as PN, signal as SG

WINDOWS = {  # name: (formation first, formation last, data limit)
    "design 1974-1999": ("1974-01-31", "1999-11-30", "1999-12-31"),
    "test 2000-2024": ("2000-01-31", "2024-11-30", "2024-12-31"),
}
ERAS = (("2000-02", "2014-12"), ("2015-01", "2024-12"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("data/raw.pkl"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    a = ap.parse_args()
    if a.cache.exists():
        raw = pickle.loads(a.cache.read_bytes())
    else:
        import wrds
        from .pull import pull
        raw = pull(wrds.Connection())
        a.cache.parent.mkdir(parents=True, exist_ok=True)
        a.cache.write_bytes(pickle.dumps(raw))
    panel = PN.build_panel(raw["msf"], raw["delist"])
    a.out.mkdir(parents=True, exist_ok=True)
    for name, (first, last, limit) in WINDOWS.items():
        rec = SG.quarterly_records(raw["fundq"], raw["links"], limit)
        p = panel[(panel["date"] >= pd.Timestamp(first) - pd.DateOffset(months=6)) & (panel["date"] <= pd.Timestamp(limit))]
        book = BT.Book(p)
        out = BT.run(book.to_wide(SG.flags(rec, p)), book, first, last)
        out.to_csv(a.out / f"monthly_{name.split()[0]}.csv")
        n = out["net"]
        line = f"{name}: {len(n)} months, net {n.mean() * 1200:+.2f}%/yr vs market, Sharpe {BT.sharpe(n):.2f}, NW t {BT.nw_t(n):.2f}"
        if name.startswith("test"):
            line += "; eras " + ", ".join(f"{x[:4]}-{y[:4]} {BT.sharpe(n[(n.index >= pd.Period(x)) & (n.index <= pd.Period(y))]):.2f}" for x, y in ERAS)
        print(line, f"; median flagged {int(out['n_flagged'].median())}")


if __name__ == "__main__":
    main()
