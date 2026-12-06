# TaxiETA (Estimated Time of Arrival) — When are 10 million rows worth it?

**Prior Labs Advent Challenge · Day 1**

TabPFN-4 can fit 10 million rows in one context. But does every prediction need that much history?

TaxiETA uses real NYC taxi trips to measure the accuracy–runtime trade-off from 100K to 10M rows, with a focus on rare journeys. The interactive **Context Budget Advisor** turns the measured results into a practical recommendation: choose the fastest tested configuration that meets your accuracy and runtime constraints.

## 🎬 Video demo

[![Watch the TaxiETA demo](assets/TaxiETA_cover.png)](https://youtu.be/ETONdloNzKE)

Click the image to watch the video.

## What we found

| 75% | 16.9% | 10 million |
| :--- | :--- | :--- |
| Of the observed MAE improvement captured at 1M rows, with only 2.9% of the 10M runtime | Observed rare-route MAE reduction from 100K to 10M, versus 2.4% on common routes | Real historical trips supplied to TabPFN-4 in the largest run |

**More context helps, but its value varies by journey type.** The 1M configuration is a promising trade-off for this workload; the full context gives the lowest observed average error. The rare-route finding is exploratory (49 test trips; its confidence interval includes zero).

## Results

All eight configurations were evaluated on the same 1,000 April journeys. MAE is in minutes; lower is better. Times are end-to-end fit + predict for the full holdout.

| Historical rows | LightGBM MAE | TabPFN-4 MAE | LightGBM time | TabPFN-4 time |
| ---: | ---: | ---: | ---: | ---: |
| 100K | 3.908 | **3.557** | 2.56 s | 10.86 s |
| 1M | 3.747 | **3.436** | 8.80 s | 47.42 s |
| 5M | 3.682 | **3.403** | 45.39 s | 373.43 s |
| 10M | 3.644 | **3.395** | 65.01 s | 1,640.52 s |

TabPFN-4 has lower observed MAE at every matched row budget. Even its 100K run has lower observed MAE than LightGBM at 10M, although that cross-budget difference is not statistically conclusive. The 1M TabPFN-4 run also has the lowest observed 90th-percentile absolute error (7.057 min) among its four budgets.

### Are the gains reliable?

Paired trip bootstrap, 10,000 resamples; pointwise 95% confidence intervals for MAE reduction:

| TabPFN-4 expansion | Reduction (min) | 95% CI |
| --- | ---: | --- |
| 100K → 1M | 0.121 | [0.039, 0.204] |
| 100K → 10M | 0.162 | [0.077, 0.247] |
| 1M → 10M | 0.041 | [−0.011, 0.094] |
| 5M → 10M | 0.007 | [−0.022, 0.037] |

The observed overall improvement beyond 1M is not statistically conclusive. The intervals reflect holdout sampling uncertainty conditional on these runs, not variability across repeated runs. See [RESULTS.md](RESULTS.md) for detailed findings.

## Explore the dashboard — no API calls

From the directory containing `app.py`, using Python 3.10+:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app reads the saved CSVs in `output/`. These must be present in your checkout; no raw NYC dataset or API token is needed for exploration. The three views are:

- **Findings:** scaling curves, runtime trade-off and route-frequency effects.
- **Budget advisor:** filter measured configurations by model, journey type, runtime and target MAE. For instance, a 60-second limit and 3.5-minute overall MAE target selects TabPFN-4 at 1M rows.
- **Evidence:** paired confidence intervals, full metrics and individual predictions.

The advisor is retrospective; it does not train a model, predict a new journey or guarantee future performance.

## Reproduce the experiment

Data: [NYC TLC Yellow Taxi Trip Records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), January–April 2025. DuckDB processes the monthly Parquet files directly.

- Training: 10,888,552 eligible Jan–Mar trips; the most recent 10,000,000 form the context pool. The other 888,552 are outside that rolling window.
- Test: a deterministic 1,000-trip sample from 3,835,399 eligible April trips, held fixed across all eight runs.
- Budgets: nested seed-42 subsets of 100K, 1M, 5M and 10M rows. The maximum uses every row in the selected pool.
- Inputs: pickup zone, destination zone (assumed known), hour, ten-minute bin, weekday and weekend. Target: metered duration in minutes, restricted to 2–120. No recorded drop-off time, final fare, recorded distance, tolls or payment details as predictors.
- Route frequency: calculated on the full historical pool only; rare <100, medium 100–999, common ≥1,000, unseen zero.
- Baseline: local LightGBM; TabPFN-4 via the hosted client (`create_default_for_version("v4")`).

To reproduce, use a separate checkout or back up `output/` first, as the benchmark overwrites matching runs. Sufficient RAM, disk space and network access are required for full-scale experiments.

```bash
python -m unittest discover -s tests -v
python -m src.data fetch
python -m src.data prepare --max-train 10000000 --test-n 1000
python -m src.benchmark --models lightgbm --sizes 100000 1000000 5000000 10000000
```

For TabPFN-4, set `TABPFN_TOKEN` as a local environment variable using your [Prior Labs account](https://platform.priorlabs.ai/). Hosted inference sends the selected data to the API and consumes quota; never commit credentials. Run progressively after checking your quota:

```bash
python -m src.benchmark --models tabpfn4 --sizes 100000 --confirm-api-cost
python -m src.benchmark --models tabpfn4 --sizes 1000000 --confirm-api-cost
python -m src.benchmark --models tabpfn4 --sizes 5000000 --confirm-api-cost
python -m src.benchmark --models tabpfn4 --sizes 10000000 --confirm-api-cost
python -m src.analyze
```

To regenerate confidence intervals from the existing prediction CSVs, only the last command is needed.

## Repository map

```text
app.py                Interactive findings, advisor and evidence
.streamlit/config.toml Dashboard theme
src/data.py           Download, filter and prepare data with DuckDB
src/benchmark.py      Nested scaling experiments and segment metrics
src/analyze.py        Paired bootstrap analysis (offline)
src/optimizer.py      Fastest feasible measured configuration
output/              Metrics, segment results, predictions and intervals
RESULTS.md            Detailed analysis and limitations
tests/                Offline smoke tests
```

## Limitations

This is one dataset, one temporal holdout and one run per configuration. Only 49 test journeys are rare and one is unseen; subgroup findings should not be generalized without more evidence. Runtime includes hosted API overhead for TabPFN-4 versus local execution for LightGBM, not a hardware-matched speed comparison or single-trip latency. The advisor uses the same benchmark for selection and reporting, not an independently validated policy. No adaptive per-trip strategy or production deployment is claimed.

## Resources

[Prior Labs documentation](https://docs.priorlabs.ai/overview) · [TabPFN repository](https://github.com/PriorLabs/TabPFN) · [NYC TLC data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)

**Takeaway:** Ten million rows is a powerful option, not a universal default. Choose the context budget based on the workload, measured gains and operational constraints.

## Hardware and measurement protocol

Experiments were launched from a local Windows 11 laptop.

| Component | Specification |
|---|---|
| CPU | Intel Core Ultra 7 155H |
| Physical cores | 16 |
| Logical processors | 22 |
| RAM | 31.5 GiB |
| GPU | Intel Arc Graphics |
| Python | 3.14.0 |
| LightGBM | Local CPU execution, 4 threads |
| TabPFN-4 | Prior Labs hosted API |
| Remote hardware | Not known to the client |

Wall-clock runtime was measured using time.perf_counter(),
covering model initialization, fit and prediction on the
same 1,000 held-out trips.

Data downloading, preprocessing and metric calculation
were excluded from the measured runtime.

TabPFN-4 timings include client and API communication
overhead. Each configuration was measured once.

The timings represent observed benchmark execution times,
not hardware-normalized comparisons or single-trip latency.
