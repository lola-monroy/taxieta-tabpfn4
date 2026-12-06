"""Download NYC TLC public data and make leakage-safe duration features.

Data source: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
2025 Yellow Taxi monthly Parquet: d37ci6vzurychx.cloudfront.net/trip-data/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data"


def fetch(months: list[str], output_dir: Path = ROOT / "data/raw") -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for month in months:
        if len(month) != 7 or not month.startswith("2025-") or not month[5:].isdigit() or not (1 <= int(month[5:]) <= 12):
            raise ValueError(f"Invalid 2025 month: {month}")
        name = f"yellow_tripdata_{month}.parquet"
        dest = output_dir / name
        if dest.exists() and dest.stat().st_size > 10000:
            print(f"[skip] {dest}")
            continue
        url = f"{BASE_URL}/{name}"
        print(f"[download] {url}")
        tmp = dest.with_suffix(".part")
        for attempt in range(3):
            try:
                urlretrieve(url, tmp)
                if tmp.stat().st_size < 10000:
                    raise IOError("Unexpectedly small download")
                tmp.replace(dest)
                print(f"[saved] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
                break
            except Exception:
                tmp.unlink(missing_ok=True)
                if attempt == 2:
                    raise
                time.sleep(2**attempt)


def prepare(
    raw_dir: Path = ROOT / "data/raw",
    prepared_dir: Path = ROOT / "data/processed",
    max_train: int = 10_000_000,
    test_n: int = 5_000,
) -> None:
    """Use Jan-Mar 2025 as past and April 2025 as future holdout.

    If Jan-Mar has >max_train valid trips, use *the latest* max_train trips
    before April 1; this is a rolling full-context window, not a random sample.
    Nested random subsets of those rows are produced by benchmark.py.
    """
    try:
        import duckdb
    except ImportError as exc:
        raise SystemExit("Install dependencies: pip install -r requirements.txt") from exc

    files = sorted(raw_dir.glob("yellow_tripdata_2025-*.parquet"))
    wanted = {f"yellow_tripdata_2025-{m:02d}.parquet" for m in range(1, 5)}
    missing = wanted - {p.name for p in files}
    if missing:
        raise FileNotFoundError(f"Download January–April first. Missing: {', '.join(sorted(missing))}")
    if max_train < 100 or test_n < 1:
        raise ValueError("max_train must >=100 and test_n must >=1")
    prepared_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET threads=4")
    con.execute("SET preserve_insertion_order=false")
    pattern = (raw_dir / "yellow_tripdata_2025-*.parquet").as_posix().replace("'", "''")
    con.execute(f"""
        CREATE OR REPLACE TEMP VIEW clean AS
        SELECT
            tpep_pickup_datetime::TIMESTAMP AS pickup_ts,
            CAST(PULocationID AS SMALLINT) AS pu_zone,
            CAST(DOLocationID AS SMALLINT) AS do_zone,
            CAST(EXTRACT(hour FROM tpep_pickup_datetime) AS TINYINT) AS hour,
            CAST(FLOOR(EXTRACT(minute FROM tpep_pickup_datetime) / 10) AS TINYINT) AS ten_min_bin,
            CAST(EXTRACT(dow FROM tpep_pickup_datetime) AS TINYINT) AS weekday,
            CAST(EXTRACT(dow FROM tpep_pickup_datetime) IN (0, 6) AS TINYINT) AS weekend,
            CAST(EXTRACT(epoch FROM (tpep_dropoff_datetime - tpep_pickup_datetime)) / 60 AS FLOAT) AS duration_min
        FROM read_parquet('{pattern}', union_by_name=true)
        WHERE tpep_pickup_datetime >= TIMESTAMP '2025-01-01'
          AND tpep_pickup_datetime < TIMESTAMP '2025-05-01'
          AND tpep_dropoff_datetime > tpep_pickup_datetime
          AND EXTRACT(epoch FROM (tpep_dropoff_datetime - tpep_pickup_datetime)) BETWEEN 120 AND 7200
          AND PULocationID BETWEEN 1 AND 263
          AND DOLocationID BETWEEN 1 AND 263
    """)
    all_train = con.execute("SELECT COUNT(*) FROM clean WHERE pickup_ts < TIMESTAMP '2025-04-01'").fetchone()[0]
    all_test = con.execute("SELECT COUNT(*) FROM clean WHERE pickup_ts >= TIMESTAMP '2025-04-01'").fetchone()[0]
    if all_train < 1 or all_test < 1:
        raise ValueError("Expected both training and April test rows. Check files.")
    train_path = (prepared_dir / "train.parquet").as_posix().replace("'", "''")
    test_path = (prepared_dir / "test.parquet").as_posix().replace("'", "''")
    # Descending order is intentional: the full model sees all rows in the most
    # recent rolling window, up to 10M. No future trips leak into this context.
    con.execute(f"""
        COPY (
            SELECT pu_zone, do_zone, hour, ten_min_bin, weekday, weekend, duration_min
            FROM clean WHERE pickup_ts < TIMESTAMP '2025-04-01'
            ORDER BY pickup_ts DESC, pu_zone, do_zone
            LIMIT {int(max_train)}
        ) TO '{train_path}' (FORMAT parquet, COMPRESSION zstd)
    """)
    # Random but deterministic fixed held-out trips, identical for every model
    # and row budget. We only sample the EVALUATION set to keep API cost modest.
    con.execute(f"""
        COPY (
            SELECT pu_zone, do_zone, hour, ten_min_bin, weekday, weekend, duration_min
            FROM clean WHERE pickup_ts >= TIMESTAMP '2025-04-01'
            ORDER BY hash(pickup_ts, pu_zone, do_zone, duration_min)
            LIMIT {int(test_n)}
        ) TO '{test_path}' (FORMAT parquet, COMPRESSION zstd)
    """)
    metadata = {
        "source": "NYC TLC Yellow Taxi, monthly 2025 Parquet",
        "train_dates": "2025-01-01 through 2025-03-31 inclusive",
        "test_dates": "2025-04-01 through 2025-04-30 inclusive",
        "train_available_after_filter": int(all_train),
        "train_used": int(min(all_train, max_train)),
        "train_rows_outside_rolling_context": int(max(0, all_train - max_train)),
        "holdout_available_after_filter": int(all_test),
        "holdout_used": int(min(all_test, test_n)),
        "label": "metered trip duration in minutes (2 to 120)",
        "leakage_controls": [
            "Temporal train/test split",
            "Never use dropoff datetime, fare, tip, trip_distance, tolls, payment or surcharges as features",
            "Route support counts computed on train only",
        ],
    }
    (prepared_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))
    con.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Get and prepare 2025 NYC Yellow Taxi data")
    parser.add_argument("command", choices=["fetch", "prepare"])
    parser.add_argument("--months", nargs="+", default=[f"2025-{m:02d}" for m in range(1, 5)])
    parser.add_argument("--max-train", type=int, default=10_000_000)
    parser.add_argument("--test-n", type=int, default=5_000)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch(args.months)
    else:
        prepare(max_train=args.max_train, test_n=args.test_n)


if __name__ == "__main__":
    main()
