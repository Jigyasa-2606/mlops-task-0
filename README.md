# MLOps Task 0 — Rolling-Mean Signal Batch Job

A minimal, deterministic, Dockerized batch job that:

1. Loads run configuration from YAML.
2. Reads an OHLCV CSV (`data.csv`, 10,000 rows).
3. Computes a rolling mean on `close`.
4. Generates a binary signal: `1` if `close > rolling_mean`, else `0`.
5. Writes a structured `metrics.json` and a detailed `run.log`.
6. Exits `0` on success and non-zero on any validation/runtime error.
   `metrics.json` is written in **both** success and error paths.

---

## Repository layout

```
.
├── run.py              # Entry point (CLI)
├── config.yaml         # seed, window, version
├── data.csv            # 10,000-row OHLCV dataset
├── requirements.txt    # Pinned Python deps
├── Dockerfile          # python:3.9-slim base
├── .dockerignore
├── README.md
├── metrics.json        # Sample output from a successful run
└── run.log             # Sample log from a successful run
```

---

## CLI

The program is invoked **exactly** as specified in the assessment — no hard-coded paths:

```bash
python run.py \
  --input  data.csv \
  --config config.yaml \
  --output metrics.json \
  --log-file run.log
```

All four arguments are required.

---

## Local run

```bash
# 1. Create a virtual environment (Python 3.9+)
python3 -m venv .venv
source .venv/bin/activate

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. Run the job
python run.py --input data.csv --config config.yaml \
              --output metrics.json --log-file run.log

# 4. Inspect outputs
cat metrics.json
cat run.log
```

Expected exit code: `0`. The final `metrics.json` is also printed to stdout.

---

## Docker

The image is self-contained — `data.csv` and `config.yaml` are baked in.

### Build & run (exact evaluation commands)

```bash
docker build -t mlops-task .
docker run --rm mlops-task
```

The container:

- Runs the pipeline with the bundled `data.csv` and `config.yaml`.
- Writes `metrics.json` and `run.log` inside the container at `/app/`.
- Prints the final `metrics.json` to **stdout**.
- Exits `0` on success, non-zero on failure.

### Persisting the outputs to the host (optional)

If you want to keep `metrics.json` / `run.log` after `--rm`, mount a host directory:

```bash
mkdir -p out
docker run --rm -v "$(pwd)/out:/app/out" mlops-task \
  python run.py --input data.csv --config config.yaml \
                --output out/metrics.json --log-file out/run.log
```

---

## Configuration (`config.yaml`)

```yaml
seed: 42        # numpy.random.seed(seed) — required for reproducibility
window: 5       # rolling-mean window (must be a positive int)
version: "v1"   # carried into metrics.json under "version"
```

All three keys are required and validated at startup. Bad types or missing
keys produce an error JSON and a non-zero exit.

---

## Pipeline contract

| Step | Behavior |
|------|----------|
| Config validation | Required keys: `seed` (int), `window` (int ≥ 1), `version` (non-empty str). |
| Determinism       | `numpy.random.seed(seed)` is set immediately after config validation. |
| Data validation   | File must exist, be non-empty, parse as CSV, contain a numeric `close` column with no NaNs. |
| Rolling mean      | `pandas.Series.rolling(window).mean()`. The first `window − 1` rows are NaN by design. |
| Signal            | `signal = 1 if close > rolling_mean else 0`. **Warm-up rows (NaN rolling mean) deterministically receive `signal = 0`.** This is documented in the log line: *"Rolling mean produced N warm-up NaN row(s) ... their signal forced to 0"*. |
| Metrics           | `rows_processed = len(df)`, `signal_rate = mean(signal)` (over **all** rows including warm-up), `latency_ms = round((t_end − t_start) * 1000)`. |

---

## Output: `metrics.json`

### Success

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4989,
  "latency_ms": 19,
  "seed": 42,
  "status": "success"
}
```

### Error (any validation or runtime failure)

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Input file not found: nope.csv"
}
```

`metrics.json` is **always** written, including on error. Exit code is non-zero on error.

---

## Logging (`run.log`)

Structured single-line records via Python's `logging` module:

```
2026-06-02T10:52:16+0530 | INFO | Job start | input=data.csv | config=config.yaml | output=metrics.json
2026-06-02T10:52:16+0530 | INFO | Config loaded and validated: seed=42, window=5, version=v1
2026-06-02T10:52:16+0530 | INFO | Random seed set: numpy.random.seed(42)
2026-06-02T10:52:16+0530 | INFO | Loaded dataset: rows=10000, columns=[...]
2026-06-02T10:52:16+0530 | INFO | Computing rolling mean on `close` with window=5
2026-06-02T10:52:16+0530 | INFO | Generating binary signal (close > rolling_mean -> 1, else 0; rows with NaN rolling_mean -> 0)
2026-06-02T10:52:16+0530 | INFO | Rolling mean produced 4 warm-up NaN row(s) (first window-1); their signal forced to 0
2026-06-02T10:52:16+0530 | INFO | Metrics summary: rows_processed=10000, signal_rate=0.4989, latency_ms=19
2026-06-02T10:52:16+0530 | INFO | Wrote metrics file: metrics.json
2026-06-02T10:52:16+0530 | INFO | Job end | status=success
```

Logs include: job start timestamp, config loaded + validated values, rows
loaded, processing steps, warm-up NaN handling, metrics summary, job end +
status, and any exceptions / validation errors with full tracebacks
(via `logger.exception`) for unexpected failures.

---

## Determinism

The pipeline performs no random sampling, but `numpy.random.seed(config.seed)`
is set as required so that any future stochastic step inherits a fixed seed.
Running the job twice on the same `data.csv` / `config.yaml` produces
**bit-identical** `metrics.json` (modulo `latency_ms`, which is wall-clock).

Verify locally:

```bash
python run.py --input data.csv --config config.yaml --output a.json --log-file a.log
python run.py --input data.csv --config config.yaml --output b.json --log-file b.log
python -c "import json; a=json.load(open('a.json')); b=json.load(open('b.json'));
           a.pop('latency_ms'); b.pop('latency_ms'); assert a == b; print('OK')"
```

---

## Error handling matrix

| Scenario                              | Behavior                                                |
|---------------------------------------|---------------------------------------------------------|
| Missing input file                    | `error_message: "Input file not found: ..."`, exit 1    |
| Empty input file                      | `error_message: "Input file is empty: ..."`, exit 1     |
| Malformed CSV                         | `error_message: "Invalid CSV format in ..."`, exit 1    |
| Missing `close` column                | Lists available columns in `error_message`, exit 1      |
| `close` column non-numeric / has NaNs | Descriptive `error_message`, exit 1                     |
| Missing config file                   | `error_message: "Config file not found: ..."`, exit 1   |
| Missing required config keys          | `error_message: "Config missing required keys: [...]"`, exit 1 |
| Wrong config types                    | Type-specific `error_message`, exit 1                   |
| `window > rows`                       | Descriptive `error_message`, exit 1                     |
| Any other unexpected exception        | Logged with full traceback, error JSON written, exit 2  |

---

## Dependencies (`requirements.txt`)

```
pandas==2.2.2
numpy==1.26.4
PyYAML==6.0.1
```

Pinned for reproducibility.
