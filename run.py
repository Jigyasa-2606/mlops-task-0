"""
MLOps Task 0 - Batch job entry point.

Pipeline:
    1. Parse CLI args
    2. Configure logging (file + stdout)
    3. Load + validate YAML config (seed, window, version)
    4. Seed numpy for reproducibility
    5. Load + validate input CSV (must contain `close`)
    6. Compute rolling mean on `close` (window from config)
    7. Generate binary signal: 1 if close > rolling_mean, else 0
       (rows where rolling_mean is NaN -- the first window-1 rows --
        deterministically receive signal = 0)
    8. Compute metrics (rows_processed, signal_rate, latency_ms)
    9. Write metrics.json (success or error) and exit 0 / non-zero
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from typing import Any, Dict

import numpy as np
import pandas as pd
import yaml

REQUIRED_CONFIG_KEYS = ("seed", "window", "version")
REQUIRED_DATA_COLUMN = "close"


class ConfigError(Exception):
    """Raised when config is missing fields or has invalid values."""


class DataError(Exception):
    """Raised when the input dataset is missing, empty, or malformed."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MLOps Task 0 - rolling-mean signal batch job",
    )
    parser.add_argument("--input", required=True, help="Path to input CSV (OHLCV)")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--output", required=True, help="Path to write metrics JSON")
    parser.add_argument("--log-file", required=True, help="Path to write run log")
    return parser.parse_args()


def configure_logging(log_file: str) -> logging.Logger:
    log_dir = os.path.dirname(os.path.abspath(log_file))
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger("mlops_task")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
    )

    file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stderr)
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    return logger


def load_config(path: str, logger: logging.Logger) -> Dict[str, Any]:
    if not os.path.isfile(path):
        raise ConfigError(f"Config file not found: {path}")

    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigError(
            f"Config root must be a mapping, got {type(raw).__name__}"
        )

    missing = [k for k in REQUIRED_CONFIG_KEYS if k not in raw]
    if missing:
        raise ConfigError(f"Config missing required keys: {missing}")

    seed = raw["seed"]
    window = raw["window"]
    version = raw["version"]

    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ConfigError(f"`seed` must be an int, got {type(seed).__name__}")
    if not isinstance(window, int) or isinstance(window, bool) or window < 1:
        raise ConfigError(f"`window` must be a positive int, got {window!r}")
    if not isinstance(version, str) or not version.strip():
        raise ConfigError(f"`version` must be a non-empty string, got {version!r}")

    logger.info(
        "Config loaded and validated: seed=%s, window=%s, version=%s",
        seed, window, version,
    )
    return {"seed": seed, "window": window, "version": version}


def load_data(path: str, logger: logging.Logger) -> pd.DataFrame:
    if not os.path.isfile(path):
        raise DataError(f"Input file not found: {path}")
    if os.path.getsize(path) == 0:
        raise DataError(f"Input file is empty: {path}")

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise DataError(f"Input file has no parseable data: {path}") from exc
    except pd.errors.ParserError as exc:
        raise DataError(f"Invalid CSV format in {path}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise DataError(f"Input file is not valid UTF-8: {path}") from exc

    if df.shape[0] == 0:
        raise DataError(f"Input file has zero data rows: {path}")
    if REQUIRED_DATA_COLUMN not in df.columns:
        raise DataError(
            f"Required column '{REQUIRED_DATA_COLUMN}' not found. "
            f"Available columns: {list(df.columns)}"
        )
    if not pd.api.types.is_numeric_dtype(df[REQUIRED_DATA_COLUMN]):
        raise DataError(
            f"Column '{REQUIRED_DATA_COLUMN}' must be numeric, "
            f"got dtype={df[REQUIRED_DATA_COLUMN].dtype}"
        )
    if df[REQUIRED_DATA_COLUMN].isna().any():
        n_nan = int(df[REQUIRED_DATA_COLUMN].isna().sum())
        raise DataError(
            f"Column '{REQUIRED_DATA_COLUMN}' contains {n_nan} NaN value(s)"
        )

    logger.info("Loaded dataset: rows=%d, columns=%s", len(df), list(df.columns))
    return df


def compute_signal(
    df: pd.DataFrame, window: int, logger: logging.Logger
) -> pd.DataFrame:
    if window > len(df):
        raise DataError(
            f"window ({window}) is larger than number of rows ({len(df)})"
        )

    logger.info("Computing rolling mean on `close` with window=%d", window)
    df = df.copy()
    df["rolling_mean"] = df[REQUIRED_DATA_COLUMN].rolling(window=window).mean()

    logger.info(
        "Generating binary signal (close > rolling_mean -> 1, else 0; "
        "rows with NaN rolling_mean -> 0)"
    )
    signal = (df[REQUIRED_DATA_COLUMN] > df["rolling_mean"]).fillna(False)
    df["signal"] = signal.astype(int)

    n_warmup = int(df["rolling_mean"].isna().sum())
    logger.info(
        "Rolling mean produced %d warm-up NaN row(s) (first window-1); "
        "their signal forced to 0",
        n_warmup,
    )
    return df


def write_metrics(path: str, payload: Dict[str, Any], logger: logging.Logger) -> None:
    out_dir = os.path.dirname(os.path.abspath(path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    logger.info("Wrote metrics file: %s", path)


def main() -> int:
    args = parse_args()
    logger = configure_logging(args.log_file)

    t_start = time.perf_counter()
    logger.info("Job start | input=%s | config=%s | output=%s",
                args.input, args.config, args.output)

    version = "unknown"
    try:
        config = load_config(args.config, logger)
        version = config["version"]

        np.random.seed(config["seed"])
        logger.info("Random seed set: numpy.random.seed(%d)", config["seed"])

        df = load_data(args.input, logger)
        df = compute_signal(df, config["window"], logger)

        rows_processed = int(len(df))
        signal_rate = float(df["signal"].mean())
        latency_ms = int(round((time.perf_counter() - t_start) * 1000))

        metrics = {
            "version": version,
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": round(signal_rate, 4),
            "latency_ms": latency_ms,
            "seed": config["seed"],
            "status": "success",
        }
        logger.info(
            "Metrics summary: rows_processed=%d, signal_rate=%.4f, latency_ms=%d",
            rows_processed, signal_rate, latency_ms,
        )

        write_metrics(args.output, metrics, logger)
        logger.info("Job end | status=success")

        print(json.dumps(metrics, indent=2))
        return 0

    except (ConfigError, DataError) as exc:
        logger.error("Validation error: %s", exc)
        error_payload = {
            "version": version,
            "status": "error",
            "error_message": str(exc),
        }
        try:
            write_metrics(args.output, error_payload, logger)
        except Exception as write_exc:
            logger.error("Failed to write error metrics file: %s", write_exc)
        logger.info("Job end | status=error")
        print(json.dumps(error_payload, indent=2))
        return 1

    except Exception as exc:
        logger.exception("Unexpected error: %s", exc)
        error_payload = {
            "version": version,
            "status": "error",
            "error_message": f"{type(exc).__name__}: {exc}",
        }
        try:
            write_metrics(args.output, error_payload, logger)
        except Exception as write_exc:
            logger.error("Failed to write error metrics file: %s", write_exc)
        logger.info("Job end | status=error")
        print(json.dumps(error_payload, indent=2))
        return 2


if __name__ == "__main__":
    sys.exit(main())
