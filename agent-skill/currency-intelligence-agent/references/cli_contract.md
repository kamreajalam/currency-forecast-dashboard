# Currency Intelligence Agent CLI Contract (`schema_version: "1.0"`)

The headless CLI entrypoint `scripts/currency_cli.py` exposes the framework-independent backend (`src.core.intelligence`) to AI agents using pure standard-library CLI parsing (`argparse`) and strict RFC 8259 JSON output.

All commands share a deterministic response envelope separating observed central-bank reference data from model-generated forecasts and listing structural limitations.

---

## Execution Modes

`scripts/cli_common.py` automatically detects whether the CLI is running inside a repository checkout or from an extracted standalone release bundle (`scripts/_backend/`):

- **Repository-integrated mode (from repository root):**
  ```bash
  python agent-skill/currency-intelligence-agent/scripts/currency_cli.py <command> [flags]
  ```
- **Standalone extracted ZIP mode (from extracted `currency-intelligence-agent/` root):**
  ```bash
  python scripts/currency_cli.py <command> [flags]
  ```

Both modes share identical subcommands, arguments, exit codes, and JSON schemas.

---

## 1. JSON Envelope Schema

### Success Response (`ok: true`, exit code `0`)

```json
{
  "ok": true,
  "schema_version": "1.0",
  "command": "convert | history | compare | forecast | research",
  "data_source": "Frankfurter API (ECB daily reference rates)",
  "rate_type": "ECB daily reference rate (non-executable)",
  "observed": {},
  "model_generated": null,
  "limitations": []
}
```

- For `convert`, `history`, `compare`, and `research`, `"model_generated"` is always `null`.
- For `forecast`, `"observed"` contains historical reference observations only, and `"model_generated"` contains all predictions, walk-forward validation metrics, and step projections.

### Error Response (`ok: false`, non-zero exit code)

Errors are serialized as structured JSON to `stdout` with no Python tracebacks in `stdout` or `stderr`.

```json
{
  "ok": false,
  "schema_version": "1.0",
  "command": "forecast",
  "data_source": "Frankfurter API (ECB daily reference rates)",
  "rate_type": "ECB daily reference rate (non-executable)",
  "error": {
    "code": "INSUFFICIENT_DATA",
    "type": "InsufficientObservationsError",
    "message": "Human-readable diagnostic message.",
    "exit_code": 4
  },
  "observed": null,
  "model_generated": null,
  "limitations": [
    "No partial, interpolated, or fabricated financial values are returned when an error occurs."
  ]
}
```

---

## 2. Deterministic Exit Codes

| Exit Code | Error Code(s) | Cause |
| :---: | :--- | :--- |
| `0` | — | Command succeeded (`ok: true`). |
| `1` | `UNEXPECTED_ERROR` | Unexpected runtime failure safely trapped as JSON. |
| `2` | `INVALID_ARGUMENT`, `INVALID_DATE_RANGE` | Invalid CLI syntax/flags, malformed pair format, bad numeric bounds, strict `YYYY-MM-DD` date parse errors, `start > end`, future date ranges, identical `--base` and `--target` for history/forecast, or unknown benchmark pair filter. |
| `3` | `INVALID_CURRENCY`, `UNSUPPORTED_CURRENCY` | Malformed non-3-letter currency code or currency unsupported by the ECB via Frankfurter. |
| `4` | `INSUFFICIENT_DATA`, `FORECASTING_ERROR` | Empty API series, insufficient observations for walk-forward training/lag lookback (`min_train_size`), or missing/empty Phase 2G–2K benchmark CSVs. |
| `5` | `API_CONNECTION_ERROR`, `API_HTTP_ERROR`, `API_RESPONSE_ERROR`, `HISTORICAL_DATA_ERROR` | Upstream network failure, timeout, HTTP error status, or malformed/non-positive provider payload. |

---

## 3. Command Specifications

### 3.1 `convert`

Convert a non-negative finite monetary amount using the latest ECB daily reference rate.

```bash
# Repository-integrated mode
python agent-skill/currency-intelligence-agent/scripts/currency_cli.py convert --amount 100 --base EUR --target USD

# Standalone extracted ZIP mode
python scripts/currency_cli.py convert --amount 100 --base EUR --target USD
```

| Argument | Required | Default | Description |
| :--- | :---: | :--- | :--- |
| `--amount` | Yes | — | Non-negative finite numeric amount to convert. |
| `--base` | Yes | — | Three-letter ISO base currency code (e.g. `EUR`). |
| `--target` | Yes | — | Three-letter ISO target currency code (e.g. `USD`). |

**`observed` fields:** `pair`, `base_currency`, `target_currency`, `convention`, `original_amount`, `exchange_rate`, `inverse_rate`, `converted_amount`, `is_identity_pair`.  
**`model_generated`:** `null`.

---

### 3.2 `history`

Analyze historical ECB exchange-rate observations, summary statistics, trend classification, and daily log-return volatility (`ddof=1`).

```bash
# Repository-integrated mode
python agent-skill/currency-intelligence-agent/scripts/currency_cli.py history --base EUR --target USD --days 90 --include-series

# Standalone extracted ZIP mode
python scripts/currency_cli.py history --base EUR --target USD --days 90 --include-series
```

| Argument | Required | Default | Description |
| :--- | :---: | :--- | :--- |
| `--base` | Yes | — | Three-letter ISO base currency code. |
| `--target` | Yes | — | Three-letter ISO quote currency code (must differ from `--base`). |
| `--days` | No | `90` (if `--start` omitted) | Lookback window in calendar days (`>= 1`). Mutually exclusive with `--start`. |
| `--start` | No | — | Explicit start date (`YYYY-MM-DD`). Mutually exclusive with `--days`. |
| `--end` | No | Today (UTC) | Explicit end date (`YYYY-MM-DD`). |
| `--include-series` | No | `false` | Populate `observed.series` with dated `{"date", "rate"}` records. |

**`observed` fields:** `pair`, `base_currency`, `target_currency`, `convention`, `requested_start_date`, `requested_end_date`, `actual_start_date`, `actual_end_date`, `observations_count`, `first_rate`, `latest_rate`, `mean_rate`, `min_rate`, `min_date`, `max_rate`, `max_date`, `period_change`, `period_pct_change`, `trend_direction`, `daily_volatility_pct`, `return_observations_count`, `include_series`, `series`.  
**`model_generated`:** `null`.

---

### 3.3 `compare`

Compare multiple currency pairs using either historical normalized summaries (`--mode summary`) or a recent 14-day watchlist snapshot (`--mode watchlist`).

```bash
# Repository-integrated mode
python agent-skill/currency-intelligence-agent/scripts/currency_cli.py compare --pairs EUR/USD USD/INR GBP/USD --mode summary --days 90
python agent-skill/currency-intelligence-agent/scripts/currency_cli.py compare --mode watchlist

# Standalone extracted ZIP mode
python scripts/currency_cli.py compare --pairs EUR/USD USD/INR GBP/USD --mode summary --days 90
python scripts/currency_cli.py compare --mode watchlist
```

| Argument | Required | Default | Description |
| :--- | :---: | :--- | :--- |
| `--pairs` | No | `EUR/USD USD/INR GBP/USD` | Space- or comma-separated `BASE/TARGET` pairs. |
| `--mode` | No | `summary` | `summary` (historical summary stats, latest/previous rates, Base=100 normalized comparison) or `watchlist` (14-day lookback latest vs previous ECB rates). |
| `--days` | No | `90` (`summary` only) | Lookback days (`>= 1`). Valid only with `--mode summary`. |
| `--start` | No | — | Explicit `YYYY-MM-DD` start date. Valid only with `--mode summary`. |
| `--end` | No | Today (UTC) | End or snapshot reference date (`YYYY-MM-DD`). |

**`observed` fields:** `mode`, `requested_pairs`, `pair_summaries`, `normalized_comparison` (`null` in `watchlist` mode; Base=100 indexed series dict in `summary` mode), `latest_reference_rates`, `errors`, plus window metadata.  
**`model_generated`:** `null`.

---

### 3.4 `forecast`

Run expanding-window walk-forward validation across all four candidate models and generate a next-observation forecast. By default, **`PersistenceForecaster`** is retained as the production default regardless of marginal in-window MAE differences unless `--experimental-best` is explicitly supplied.

```bash
# Repository-integrated mode
python agent-skill/currency-intelligence-agent/scripts/currency_cli.py forecast --base EUR --target USD --days 180 --horizon 1

# Standalone extracted ZIP mode
python scripts/currency_cli.py forecast --base EUR --target USD --days 180 --horizon 1
```

| Argument | Required | Default | Description |
| :--- | :---: | :--- | :--- |
| `--base` | Yes | — | Three-letter ISO base currency code. |
| `--target` | Yes | — | Three-letter ISO quote currency code (must differ from `--base`). |
| `--days` | No | `180` | Historical lookback window in calendar days (`>= 1`). |
| `--end` | No | Today (UTC) | Historical upper-bound date (`YYYY-MM-DD`). |
| `--horizon` | No | `1` | Forecast horizon (`1` to `5`). Multi-step regression projections fall back to Persistence at step `+2` onward. |
| `--min-train-size` | No | `10` | Minimum initial observations for chronological walk-forward folds (`>= 10`). |
| `--experimental-best` | No | `false` | Explicitly activate the lowest in-window MAE candidate instead of the production Persistence default. |

**`observed` fields:** `pair`, `base_currency`, `target_currency`, `convention`, `requested_start_date`, `requested_end_date`, `last_observation_date`, `last_observed_rate`, `historical_observations_count`.  
**`model_generated` fields:** `production_default_model`, `selected_model`, `benchmark_best_model`, `experimental_override_active`, `forecast_horizon`, `target_date` (`null` when unknown), `forecast_rate`, `predicted_change`, `predicted_pct_change`, `walk_forward_mae`, `walk_forward_rmse`, `validation_folds_count`, `min_train_size`, `forecast_steps` (each preserving `"target_date": null`), `model_comparison`, `strategy_note`, `warning_message`.

---

### 3.5 `research`

Query frozen empirical Phase 2G, 2I, and 2K evaluation tables from `experiments/` (or `scripts/_backend/experiments/` inside the standalone ZIP bundle).

```bash
# Repository-integrated mode
python agent-skill/currency-intelligence-agent/scripts/currency_cli.py research --phase all --pair EUR/USD

# Standalone extracted ZIP mode
python scripts/currency_cli.py research --phase all --pair EUR/USD
```

| Argument | Required | Default | Description |
| :--- | :---: | :--- | :--- |
| `--phase` | No | `all` | Benchmark phase filter (`2g`, `2i`, `2k`, or `all`). |
| `--pair` | No | — | Optional currency pair filter in `BASE/TARGET` format (e.g. `EUR/USD`). |

**`observed` fields:** `requested_phase`, `pair_filter`, `production_default_model`, `production_default_rationale`, `phases` (each containing `experiment_phase`, `methodology`, `candidate_models`, `records_count`, and per-model `evaluation_metrics`, `number_of_folds`, and `improvement_relative_to_persistence`).  
**`model_generated`:** `null`.

---

## 4. Data-Source Transparency & Calendar Boundaries

- **Provider:** Frankfurter API (`https://api.frankfurter.dev/v1`), publishing European Central Bank daily reference rates at ~16:00 CET on ESCB working days.
- **Boundary Filtering:** Requests starting on weekends or ECB holidays strip any preceding backfill observation returned prior to the requested start date without failing or inventing synthetic dates.
- **Future Dates:** Future ECB holiday calendars are not guessed by adding calendar days (`+1 day`); `target_date` stays `null` wherever the next ECB publication date is unknown.
