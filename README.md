# Sales up, inventory down

A long-only stock signal from quarterly filings. **Buy firms whose sales are up on the same quarter last year while their inventory is down.** When goods leave faster than the firm restocks, demand is probably running ahead of plan, and prices seem slow to catch up.

This repo has the complete code to rebuild the signal and the backtest from WRDS (CRSP + Compustat). **No data is included**, so you need your own WRDS subscription.

## The rule

At each month-end *t*, take each firm's latest quarterly report that is public by *t* and at most 92 days old. A report is public on its report date + 1 day, or 90 days after quarter-end if there is no report date. Flag the firm if both of these hold:

1. **Sales up:** `saleq > saleq` of the same fiscal quarter a year earlier.
   - The firm also needs at least 6 of the previous 8 year-over-year sales changes, with non-zero variation. That is about three years of history.
2. **Inventory down:** `invtq < invtq` of the same fiscal quarter a year earlier, where the year-ago value is > 0.

"Same quarter a year earlier" means fiscal quarter index − 4. It is not four rows back.

**Portfolio**
- **Universe:** US common stocks (CRSP share code 10/11) on NYSE, AMEX or NASDAQ, with price ≥ $5. Micro-caps (below the NYSE 20th size percentile) are excluded.
- **Weights:** buy the flagged stocks value-weighted.
- **Holding:** each month's purchases are held 3 months, as overlapping cohorts.
- **Measurement:** returns are flagged stocks minus the value-weighted universe, after trading costs of 5–100 bp one-way by size and era.

## Results

Net of costs, measured as flagged stocks minus the market (value-weighted):

| Period | Role | Months | Sharpe | Newey-West t |
|---|---|---|---|---|
| 1974–1999 | Design (the rule was chosen here) | 311 | 0.49 | 2.26 |
| 2000–2024 | Test (run once, rules frozen first) | 299 | 0.45 | 2.46 |
| 2000–2014 / 2015–2024 | Halves of the test | | 0.47 / 0.42 | |
| 2025-02 – 2026-09 | Later check on new data | 20 | 0.42 | 0.60 |

**Other results from the original lab (not produced by this repo's code):**
- **2000–24 in plain terms:** about +2.5%/yr over the market, with a worst drawdown of −14% relative to the market.
- **Factor-adjusted:** the Fama-French 5-factor + momentum alpha is about +1.8%/yr (t ≈ 2.0).
- **The 2025–26 check:** these months use CRSP's newer CIZ files, which this repo does not read. The 2025–26 row above comes from the original lab.

**Caveats. Read these before using it.**
- **It just misses multiple-testing correction.** This was one of 87 ideas tested together. After a Holm correction its 2000–24 p-value is 0.076, just above the 0.05 bar. Treat it as promising, not proven.
- **The edge is modest,** about 2%/yr. It is weak in 2003–2012 (Sharpe ≈ 0.2).
- **Sales surprise is approximate.** It is measured against the same quarter last year, not against analyst forecasts.
- **Simulated, not traded.** The cost model is a simple size-and-era table. Past results do not guarantee future returns, and none of this is investment advice.

## Reproduce

```bash
pip install -r requirements.txt
python -m siud            # asks for your WRDS login; caches the pull in data/raw.pkl
pytest -q                 # synthetic tests, no data needed
```

Expected output: the Design and Test rows above. Monthly series go to `results/`. They are derived from licensed data, so keep them private.

**Validation.** This standalone code was checked against the original research pipeline on the same WRDS extracts:
- the signal and backtest reproduce every monthly return of the 1974–99 and 2000–24 runs exactly (max difference ~1e-17);
- the CRSP panel builder matches the original panel row for row through 2024-12.

**Data notes**
- Legacy CRSP (`crsp.msf`) ends in December 2024. Extending past that needs the CIZ files (`crsp.msf_v2`); contributions welcome.
- Compustat `comp.fundq` with the standard filters (INDL / STD / D / C).
- Firms are linked with the CCM link table (LU/LC links, primary P or C).

## Code

| File | What it does |
|---|---|
| `siud/pull.py` | WRDS queries |
| `siud/panel.py` | Monthly CRSP panel: delisting returns, firm size, NYSE micro-cap breakpoints |
| `siud/signal.py` | The signal: quarterly records, lags by fiscal quarter, timing, flags |
| `siud/backtest.py` | Universe, overlapping value-weighted cohorts, size × era costs, Sharpe and Newey-West t |

## License

MIT for the code. CRSP and Compustat data are licensed by WRDS and are not included.
