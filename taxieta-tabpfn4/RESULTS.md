# TaxiETA — When are 10 million rows worth it?

Track 3: Get the most out of it. NYC Yellow Taxi, January–March 2025 training, fixed 1,000-trip April holdout. Eight measured runs. No post-trip predictors.

| Rows | LightGBM MAE (min) | TabPFN-4 MAE (min) | TabPFN-4 elapsed (s) |
|---:|---:|---:|---:|
| 100,000 | 3.9084 | 3.5571 | 10.86 |
| 1,000,000 | 3.7470 | 3.4363 | 47.42 |
| 5,000,000 | 3.6818 | 3.4026 | 373.43 |
| 10,000,000 | 3.6437 | 3.3952 | 1640.52 |

## Findings
- 1M captures 74.6% of the observed 100K-to-10M MAE gain at 2.9% of the 10M elapsed time.
- 100K-to-10M improves overall MAE by 0.162 min (paired trip bootstrap 95% CI 0.077–0.247). The 1M-to-10M gain is 0.041 min (CI −0.011–0.094); evidence for this incremental gain is inconclusive.
- Rare routes (49 trips, fewer than 100 historical records in the fixed training pool) improve from 6.188 to 5.144 min, versus 3.179 to 3.102 on common routes (821 trips). The rare-route interval is approximately −0.0005 to 2.083 min: promising, not conclusive. Medium routes (129 trips) improve by 0.437 min (CI 0.120–0.761).
- 100K TabPFN-4 has lower observed MAE than 10M LightGBM, but the paired interval for the difference crosses zero (−0.024 to 0.202 min).

## Practical output
The Context Budget Advisor filters measured configurations by model, segment, maximum runtime and maximum MAE, then recommends the fastest feasible run. For overall MAE <= 3.5 min and runtime <= 60 s it selects 1M TabPFN-4. This is a retrospective decision aid, not a validated production routing policy.

## Limitations
One holdout, one run per configuration, small rare groups (one unseen route), pointwise bootstrap intervals without multiplicity adjustment, possible dependence between trips, and hosted API elapsed time versus local baseline elapsed time (not hardware-normalized). No claims about per-query latency, cost or performance on other datasets. Holdout records match across all eight exported files by their available feature, target and segment columns; no unique trip identifier is present. Adaptive per-trip selection has not been validated.

Reproduce the analysis without API calls: `python -m src.analyze` then `streamlit run app.py`.
