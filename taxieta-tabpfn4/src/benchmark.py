"""Nested training-set scaling benchmark: LightGBM vs hosted TabPFN-4.

Run from the repo root: python -m src.benchmark --models lightgbm --sizes 100000 1000000 full
Hosted TabPFN-4 calls require your own token and --confirm-api-cost.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["pu_zone", "do_zone", "hour", "ten_min_bin", "weekday", "weekend"]
CATEGORICAL = ["pu_zone", "do_zone"]


def load_processed(directory: Path = ROOT / "data/processed") -> tuple[pd.DataFrame, pd.DataFrame]:
    train_path = directory / "train.parquet"
    test_path = directory / "test.parquet"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError("First run: python -m src.data fetch && python -m src.data prepare")
    train = pd.read_parquet(train_path, columns=FEATURES + ["duration_min"])
    test = pd.read_parquet(test_path, columns=FEATURES + ["duration_min"])
    for df in (train, test):
        df["duration_min"] = df["duration_min"].astype("float32")
        for col in FEATURES:
            df[col] = df[col].astype("int16")
    return train, test


def as_model_features(df: pd.DataFrame) -> pd.DataFrame:
    x = df[FEATURES].copy()
    for col in CATEGORICAL:
        x[col] = pd.Categorical(x[col], categories=list(range(1, 264)))
    return x


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    truth = np.asarray(y_true, dtype=float)
    pred = np.clip(np.asarray(y_pred, dtype=float), 0.01, 120.0)
    err = np.abs(truth - pred)
    return {
        "n": int(len(truth)),
        "mae_min": float(mean_absolute_error(truth, pred)),
        "median_abs_error_min": float(np.median(err)),
        "p90_abs_error_min": float(np.quantile(err, 0.90)),
        "within_5_min_pct": float(100 * np.mean(err <= 5)),
    }


def support_bucket(test: pd.DataFrame, train_full: pd.DataFrame) -> pd.Series:
    # Route frequency must be calculated from the PAST, not the April test data.
    counts = train_full.groupby(["pu_zone", "do_zone"], observed=True).size()
    lookup = pd.MultiIndex.from_frame(test[["pu_zone", "do_zone"]])
    n = counts.reindex(lookup, fill_value=0).to_numpy()
    return pd.Series(np.select([n == 0, n < 100, n < 1000], ["unseen", "rare (<100)", "medium (100–999)"], default="common (1k+)"), index=test.index)


def get_segments(test: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    seg = pd.DataFrame(index=test.index)
    seg["all trips"] = True
    seg["overnight (00–05)"] = test["hour"].between(0, 5).to_numpy()
    seg["rush hour"] = (test["hour"].between(7, 9) | test["hour"].between(16, 18)).to_numpy()
    seg["weekend"] = (test["weekend"] == 1).to_numpy()
    buckets = support_bucket(test, train)
    for bucket in ["unseen", "rare (<100)", "medium (100–999)", "common (1k+)"]:
        seg[f"route: {bucket}"] = (buckets == bucket).to_numpy()
    return seg


def score_subgroups(y: np.ndarray, predictions: np.ndarray, segment_masks: pd.DataFrame, model: str, train_rows: int) -> list[dict]:
    result = []
    for name in segment_masks.columns:
        ix = segment_masks[name].to_numpy(bool)
        if not ix.any():
            continue
        result.append({"model": model, "train_rows": train_rows, "segment": name, **metrics(y[ix], predictions[ix])})
    return result


def predict_lightgbm(x_train: pd.DataFrame, y_train: np.ndarray, x_test: pd.DataFrame) -> np.ndarray:
    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise RuntimeError("Please pip install -r requirements.txt") from exc
    reg = lgb.LGBMRegressor(
        n_estimators=220,
        learning_rate=0.07,
        num_leaves=63,
        max_depth=-1,
        max_bin=127,
        min_child_samples=80,
        colsample_bytree=1.0,
        subsample=0.85,
        subsample_freq=1,
        random_state=42,
        n_jobs=4,
        verbosity=-1,
    )
    reg.fit(x_train, y_train, categorical_feature=CATEGORICAL)
    return reg.predict(x_test).astype(np.float32)


def predict_tabpfn4(x_train: pd.DataFrame, y_train: np.ndarray, x_test: pd.DataFrame) -> np.ndarray:
    # Deliberately import and connect only when the explicit opt-in flag is used.
    from tabpfn_client import TabPFNRegressor

    model = TabPFNRegressor.create_default_for_version("v4")
    model.fit(x_train, y_train)
    # Fit does not train new neural-net weights. All context is supplied in fit.
    return np.asarray(model.predict(x_test), dtype=np.float32)


def run(
    train: pd.DataFrame,
    test: pd.DataFrame,
    sizes: list[str],
    models: list[str],
    output_dir: Path,
    confirm_api_cost: bool,
    seed: int = 42,
) -> pd.DataFrame:
    if "tabpfn4" in models:
        if not confirm_api_cost:
            raise ValueError("TabPFN-4 uses paid/limited API tokens; add --confirm-api-cost to opt in.")
        if not os.getenv("TABPFN_TOKEN"):
            raise ValueError("Set TABPFN_TOKEN from https://platform.priorlabs.ai/account/api-keys")
    output_dir.mkdir(parents=True, exist_ok=True)
    pool_size = len(train)
    if pool_size == 0 or len(test) == 0:
        raise ValueError("Empty prepared dataset")

    requested = []
    for value in sizes:
        n = pool_size if value.lower() == "full" else int(value.replace(",", ""))
        if n < 100:
            raise ValueError("Use >=100 training rows")
        requested.append(min(n, pool_size))
    requested = sorted(set(requested))
    print(f"Training pool: {pool_size:,}; April holdout: {len(test):,}; budgets: {requested}")
    # A single deterministic permutation makes subsets nested; no test rows are
    # ever chosen for training. At largest budget, every context row is used.
    order = np.random.default_rng(seed).permutation(pool_size)
    x_test = as_model_features(test)
    y_test = test["duration_min"].to_numpy()
    segments = get_segments(test, train)
    score_path = output_dir / "metrics.csv"
    segment_path = output_dir / "segments.csv"
    # Separate baseline and API invocations must both appear in the dashboard.
    scores = pd.read_csv(score_path).to_dict('records') if score_path.exists() else []
    row_scores = pd.read_csv(segment_path).to_dict('records') if segment_path.exists() else []

    for n in requested:
        subset = train.iloc[order[:n]]
        x_train = as_model_features(subset)
        y_train = subset["duration_min"].to_numpy()
        for model in models:
            print(f"Running {model} | {n:,} training rows...")
            t0 = time.perf_counter()
            if model == "lightgbm":
                pred = predict_lightgbm(x_train, y_train, x_test)
            elif model == "tabpfn4":
                pred = predict_tabpfn4(x_train, y_train, x_test)
            else:
                raise ValueError(f"Unsupported model: {model}")
            elapsed = time.perf_counter() - t0
            row = {"model": model, "train_rows": n, "elapsed_sec": round(elapsed, 2), **metrics(y_test, pred)}
            print(json.dumps(row))
            scores = [old for old in scores if not (old['model'] == model and int(old['train_rows']) == n)]
            row_scores = [old for old in row_scores if not (old['model'] == model and int(old['train_rows']) == n)]
            scores.append(row)
            row_scores.extend(score_subgroups(y_test, pred, segments, model, n))
            # Keep predictions so the Streamlit dashboard is genuinely useful.
            output = test.copy()
            output["predicted_min"] = pred
            output["abs_error_min"] = np.abs(y_test - np.clip(pred, 0.01, 120))
            output["route_support"] = support_bucket(test, train)
            output.to_csv(output_dir / f"predictions_{model}_{n}.csv", index=False)
            pd.DataFrame(scores).sort_values(['model','train_rows']).to_csv(score_path, index=False)
            pd.DataFrame(row_scores).sort_values(['model','train_rows','segment']).to_csv(segment_path, index=False)
    return pd.DataFrame(scores)


def main() -> None:
    p = argparse.ArgumentParser(description="Scale data budgets: 100k vs 1M vs up to 10M")
    p.add_argument("--models", nargs="+", choices=["lightgbm", "tabpfn4"], default=["lightgbm"])
    p.add_argument("--sizes", nargs="+", default=["100000", "1000000", "full"])
    p.add_argument("--confirm-api-cost", action="store_true", help="Allow metered calls to Prior Labs API")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    p.add_argument("--output-dir", type=Path, default=ROOT / "output")
    args = p.parse_args()
    train, test = load_processed(args.data_dir)
    run(train, test, args.sizes, args.models, args.output_dir, args.confirm_api_cost, args.seed)


if __name__ == "__main__":
    main()
