# 90-second pitch — TaxiETA

**Problem.** A dispatch ETA is only as good as the trips it has learned from. Most routes are common, but a long tail of less-frequent pickup/dropoff combinations, unusual hours and unusual traffic regimes can get lost in a sample. That is exactly where a bad ETA is most annoying.

**Experiment.** Take real NYC yellow taxi records. Use January–March 2025 to predict trip time for a fixed April 2025 holdout. Give the *same* TabPFN-4 model 100k, 1M and up to 10M past rides, then compare it against LightGBM on the same row budgets. No cheating with the real drop-off time or actual end-of-trip distance. Unlike a random train/test split, April is genuinely in the future.

**Useful output.** A dashboard showing not only city-wide average error, but also error for rare routes, nighttime rides, and rush-hour rides. If more data helps only common routes, we should say that. If the long tail improves, we can quantify how much. And if LightGBM is better, that's a useful finding too.

**Why TabPFN-4?** This is a credible scale test because the same foundation model now supports up to 10 million training rows in one context. The experiment isolates the *value of additional rows*, rather than comparing two different model versions.

**What we actually measured.** [ADD the real metrics after running. Never invent them.] Show a chart of MAE vs 100k / 1M / full, and one grouped chart for rare routes vs common routes. Mention end-to-end inference time and the API token cost.

**Closing.** “The point isn't that 10 million is a big number. It's whether the 9.9 million extra examples make the ETA better for trips that hardly appear in a small sample.”

## What to screenshot for submission

- Dashboard: MAE vs training rows, with TabPFN-4 and LightGBM lines.
- Dashboard: error by route-frequency group (especially rare or unseen).
- Metadata: train/test row counts and clearly documented chronological split.
- A small code excerpt: `TabPFNRegressor.create_default_for_version("v4")`, `fit`, `predict`.

## Caveats to state

- This models travel time *at pickup*, assuming a destination zone is known. It does NOT predict traffic ex ante from weather, real-time GPS or road incidents.
- TLC data may contain recording errors; implausible durations and invalid zones are filtered. Filtering and any rolling window are shown in `data/processed/metadata.json`.
- The 10M cap is a maximum, not a claim that Jan–Mar necessarily contains exactly 10M valid rows.
- April is never used for fit, tuning or feature generation. Only a fixed subset of April records is used for model scoring to control inference costs.
