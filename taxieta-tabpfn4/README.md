# 🚕 TaxiETA × TabPFN-4 — Does 10M rows help the long tail?

**Prior Labs Advent Challenge:** Track 3 (get the most out of it), with a Track 2 bonus (DuckDB → TabPFN-4 → dashboard).

**Question:** If a taxi ETA model sees 100,000, 1,000,000 or *up to 10,000,000* actual historical trips, do its predictions get meaningfully better? In particular, do rare origin/destination combinations and unusual hours benefit?

**Dataset:** Public [NYC TLC Yellow Taxi Trip Records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), January–April 2025. The script downloads the four monthly Parquet files directly from TLC's official distribution endpoint. No Kaggle account or private credentials required for data.

**What you get:** Reproducible DuckDB preprocessing, a temporal holdout, nested train budgets, a LightGBM baseline, an opt-in hosted **TabPFN-4** run, route-frequency segment evaluation, and an interactive Streamlit dashboard.

## How to run (from a fresh machine)

Python 3.10+; 16–32 GB RAM recommended for full 10M-row runs. Network and enough disk space for the raw Parquet files required.

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. Download NYC monthly 2025 Parquet files (Jan, Feb, Mar, Apr)
python -m src.data fetch

# 2. Create training window + fixed future holdout with DuckDB
python -m src.data prepare --max-train 10000000 --test-n 5000

# 3. Get an honest, local baseline first (NO API costs)
python -m src.benchmark --models lightgbm --sizes 100000 1000000 full

# 4. Optional: Use TabPFN-4 cloud API; REQUIRES your token and sufficient quota.
# Linux/macOS: export TABPFN_TOKEN="your-key"
# Windows PowerShell: $env:TABPFN_TOKEN="your-key"
# See: https://platform.priorlabs.ai/account/api-keys
python -m src.benchmark --models tabpfn4 --sizes 100000 --confirm-api-cost
# Then move to 1M and full if your account permits and you accept token costs:
python -m src.benchmark --models tabpfn4 --sizes 1000000 full --confirm-api-cost

# 5. Show measured results only
streamlit run app.py
```

**Important:** Step 4 sends records to Prior Labs' hosted API; do not use confidential or personal data. This public dataset has no names. TabPFN-4 is available in `tabpfn-client >= 0.11` and is not the local open-weight default. Hosted predictions consume tokens, and large full-context requests may exceed account quota. Do not confuse these with local `tabpfn`/3.5. If you have no API access, you can still validate the pipeline and baseline, but **do not claim a TabPFN-4 result**.

## Methodology and scope

- **Train:** Jan 1–Mar 31 2025, keeping at most the **most recent 10M clean trips** in that window. If Jan–Mar has fewer, all valid trips are used. You can inspect exactly how many made it into context in `data/processed/metadata.json`. Any excess is explicitly reported.
- **Test:** A fixed, deterministic 5,000-ride sample from **April 2025**. All models and budgets predict the same rides. April is never in the training context. The small held-out set is a cost control; it is not a training-sample workaround.
- **Features available at pickup:** pickup zone, destination zone, hour, 10-minute time bin, day of week, weekend indicator. Assumes the passenger has given a destination.
- **Target:** trip duration in minutes; 2–120 minutes kept to remove recording anomalies.
- **Leakage protection:** never use the recorded drop-off time, recorded distance, final fare, tip, tolls, payment type or charges as input. All route rarity metrics are based exclusively on past training rows.
- **Nested samples:** one seed-42 random permutation of the exact same training pool; each smaller sample is contained in the next. The full run uses **every row** in that up-to-10M pool.
- **Metrics:** mean absolute error (MAE), median error, 90th percentile error and share within ±5 minutes. Evaluate rare and unseen routes, overnight and rush hour separately. Report end-to-end fit+predict wall time for the chosen runtime/environment.
- **Baselines:** LightGBM at each size, in addition to TabPFN-4 at each size. A larger context does not automatically imply a better result; evidence decides.

## Files

```text
src/data.py         Download + DuckDB cleaning + chronological split
src/benchmark.py    Train-size scaling; LightGBM / hosted TabPFN-4; segment metrics
app.py              Streamlit dashboard based strictly on measured output
PITCH.md            90-second submission story + caveats
output/             Actual benchmark metrics and per-trip predictions (generated)
tests/test_smoke.py Offline metrics and LightGBM tests
```

## Outputs and interpretation

- `output/metrics.csv`: one result for each `{model, training_rows}` pair.
- `output/segments.csv`: breakdowns for **rare route (<100 trips)**, unseen routes, overnight, rush-hour, weekends and common routes. Route support categories are fixed from the *full, historical training pool*.
- `output/predictions_<model>_<n>.csv`: actual vs predicted April duration, error, route-support bucket.
- `data/processed/metadata.json`: actual train/test counts, dates, context cutoff and excluded rows.

**How to make a useful claim:** Say *“TabPFN-4 improved [actual metric] on rare routes going from 100k to N rows, at a cost of [actual runtime/tokens]”*. If there is no improvement, say that. **Don't say you processed 10M unless `metadata.json` confirms the count.**

## Quick smoke test (no network, no account)

```bash
python -m unittest discover -s tests -v
```

This test uses generated rows solely to validate the code path. It is **not** presented as TabPFN-4 evidence.

## Documentation

- [Prior Labs docs](https://docs.priorlabs.ai/overview)
- [Selecting TabPFN model version](https://docs.priorlabs.ai/models/selecting-model-version)
- [Official TabPFN client](https://github.com/PriorLabs/tabpfn-client)
- [TabPFN-4 technical preview](https://priorlabs.ai/technical-reports/tabpfn-4-preview)
- [NYC TLC official taxi trip data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)

**Note:** This project does not ship NYC data, paid-model outputs or API credentials. Real model evaluation must be run by whoever has access to the API.
