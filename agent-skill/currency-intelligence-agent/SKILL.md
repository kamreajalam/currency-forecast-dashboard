---
name: currency-intelligence-agent
description: "Convert currencies, analyze historical ECB exchange-rate trends and daily volatility, compare multiple pairs, inspect empirical FX benchmarks, and generate walk-forward Persistence forecasts via the headless Currency Intelligence CLI when users ask about exchange rates, forex conversion, or currency forecasts."
license: MIT
compatibility: "Requires Python >=3.11, headless dependencies (requests, numpy, scikit-learn), and outbound HTTPS to api.frankfurter.dev for live rate queries (research works offline). Supports both standalone extracted ZIP (scripts/_backend/) and repository execution. No API key required."
metadata:
  version: "1.0.0"
  author: "Md Kamreaj Alam"
  category: "finance"
  tags: "finance, forex, currency-conversion, exchange-rates, historical-analysis, forecasting, ecb"
  schema_version: "1.0"
  data_source: "Frankfurter API (ECB daily reference rates)"
  production_default_model: "PersistenceForecaster"
  integration_mode: "standalone-zip-and-repository"
  repository: "https://github.com/kamreajalam/currency-forecast-dashboard"
---

# Currency Intelligence Agent

Headless CLI skill exposing authentic European Central Bank (ECB) daily reference rates, indicative currency conversions, historical trend/volatility analytics, multi-pair comparisons, walk-forward forecasting, and empirical benchmark research via `scripts/currency_cli.py`.

## Agent Execution Workflow

Follow these five steps whenever handling a currency request:

1. **Identify the task:** Map the user's request to conversion, historical trend/volatility analysis, multi-pair comparison, next-observation forecasting, or model benchmark research.
2. **Select the CLI command:** Choose one of `convert`, `history`, `compare`, `forecast`, or `research` using only supported flags listed below.
3. **Execute the headless CLI:**
   - **Standalone extracted ZIP mode:** Run `python scripts/currency_cli.py <command> ...` from the extracted bundle root.
   - **Repository mode:** Run `python agent-skill/currency-intelligence-agent/scripts/currency_cli.py <command> ...` from the repository root.
   - The CLI outputs strict JSON to `stdout` without loading Streamlit or printing tracebacks.
4. **Parse the JSON envelope (`schema_version: "1.0"`):**
   - Check `"ok"`. If `false`, inspect `"error.code"`, `"error.message"`, and exit code (`1`–`5`) defined in `references/cli_contract.md`.
   - Read factual reference measurements from `"observed"`.
   - Read predictions only from `"model_generated"` (`null` for non-forecast commands).
   - Surface applicable caveats from `"limitations"`.
5. **Present grounded results cleanly:** Distinguish observed ECB rates and dates from model forecasts, state whether rates are non-executable ECB daily references, and cite verified numbers only.

---

## CLI Commands & Capabilities

All commands delegate directly to `src.core.intelligence` and return the canonical JSON envelope (`schema_version: "1.0"`). See `references/cli_contract.md` and `assets/example_responses.json` for full field schemas and response samples.

### 1. Currency Conversion (`convert`)

Calculate an indicative, unrounded conversion and inverse rate using the latest available ECB daily reference rate.

- **Required flags:** `--amount <FLOAT>`, `--base <ISO>`, `--target <ISO>`
- **Example:**
  ```bash
  python agent-skill/currency-intelligence-agent/scripts/currency_cli.py convert --amount 100 --base EUR --target USD
  ```
- **Outputs (`observed`):** `pair`, `convention`, `original_amount`, `exchange_rate`, `inverse_rate`, `converted_amount`, `is_identity_pair`.

### 2. Historical Analysis, Trend & Volatility (`history`)

Retrieve authentic ECB observations over a date window and compute summary statistics (`first_rate`, `latest_rate`, `mean_rate`, `min_rate`/`min_date`, `max_rate`/`max_date`), `period_change`, `period_pct_change`, `trend_direction` (`Upward`, `Downward`, or `Range-Bound`), and `daily_volatility_pct` (sample std dev `ddof=1` of daily log returns).

- **Required flags:** `--base <ISO>`, `--target <ISO>`
- **Optional flags:** `--days <INT>` (default `90`; mutually exclusive with `--start`), `--start <YYYY-MM-DD>`, `--end <YYYY-MM-DD>` (default today UTC), `--include-series`
- **Examples:**
  ```bash
  python agent-skill/currency-intelligence-agent/scripts/currency_cli.py history --base EUR --target USD --days 90
  python agent-skill/currency-intelligence-agent/scripts/currency_cli.py history --base USD --target INR --start 2026-01-01 --end 2026-03-31 --include-series
  ```

### 3. Multi-Pair Comparison (`compare`)

Compare currency pairs across a historical window (`summary` mode with Base=100 normalized indices and summary statistics) or inspect the latest vs previous ECB snapshot within a 14-day lookback (`watchlist` mode).

- **Optional flags:**
  - `--pairs <BASE/TARGET ...>` (default: `EUR/USD USD/INR GBP/USD`; space- or comma-separated)
  - `--mode summary|watchlist` (default: `summary`)
  - `--days <INT>` (default `90`, `summary` mode only), `--start <YYYY-MM-DD>` (`summary` mode only), `--end <YYYY-MM-DD>` (default today UTC)
- **Examples:**
  ```bash
  python agent-skill/currency-intelligence-agent/scripts/currency_cli.py compare --pairs EUR/USD USD/INR GBP/USD --mode summary --days 90
  python agent-skill/currency-intelligence-agent/scripts/currency_cli.py compare --mode watchlist
  ```

### 4. Walk-Forward Forecasting (`forecast`)

Run expanding-window chronological walk-forward validation across `PersistenceForecaster`, `MeanForecaster`, `LinearRegressionForecaster`, and `RidgeRegressionForecaster` (`alpha=1.0`), then generate next-observation predictions. **`PersistenceForecaster` is active by default** unless `--experimental-best` is explicitly supplied.

- **Required flags:** `--base <ISO>`, `--target <ISO>`
- **Optional flags:** `--days <INT>` (default `180`), `--end <YYYY-MM-DD>` (default today UTC), `--horizon <1..5>` (default `1`), `--min-train-size <INT>` (default `10`, minimum `10`), `--experimental-best`
- **Examples:**
  ```bash
  python agent-skill/currency-intelligence-agent/scripts/currency_cli.py forecast --base EUR --target USD --days 180 --horizon 1
  python agent-skill/currency-intelligence-agent/scripts/currency_cli.py forecast --base GBP --target USD --days 180 --horizon 1 --experimental-best
  ```
- **Model behavior:** `observed` reports `last_observation_date`, `last_observed_rate`, and `historical_observations_count`. `model_generated` reports `selected_model`, `production_default_model`, `benchmark_best_model`, `walk_forward_mae`, `walk_forward_rmse`, `validation_folds_count`, `forecast_steps`, `model_comparison`, and `target_date: null`. For `--experimental-best` with regression models and `--horizon > 1`, steps `+2` onward fall back transparently to Persistence carry-forward.

### 5. Empirical Research Benchmarks (`research`)

Inspect saved Phase 2G, 2I, and 2K evaluation tables from `experiments/` offline without fabricating metrics.

- **Optional flags:** `--phase 2g|2i|2k|all` (default: `all`), `--pair <BASE/TARGET>` (e.g., `EUR/USD`, `USD/INR`, `GBP/USD`)
- **Example:**
  ```bash
  python agent-skill/currency-intelligence-agent/scripts/currency_cli.py research --phase all --pair EUR/USD
  ```

---

## Installation & Compatibility

This skill supports **both standalone release ZIP execution and repository-integrated execution**:

- **Standalone extracted ZIP mode (no Git clone required):**
  The built distribution archive (`currency-intelligence-agent-<version>.zip`) packages its own `scripts/_backend/src/` backend modules, the three runtime research CSV files under `scripts/_backend/experiments/`, and `LICENSE`. After extracting the ZIP into an environment with headless dependencies installed (`pip install -r requirements.txt`), execute commands directly from the extracted directory:
  ```bash
  python scripts/currency_cli.py research --phase all
  ```
- **Repository mode:**
  From a `currency-forecast-dashboard` checkout, `scripts/cli_common.py` locates the enclosing repository root automatically:
  ```bash
  pip install -r agent-skill/currency-intelligence-agent/requirements.txt
  python agent-skill/currency-intelligence-agent/scripts/currency_cli.py research --phase all
  ```
  *(Note: Copying the unbundled `agent-skill/currency-intelligence-agent/` folder directly from Git without running `scripts/build_skill_bundle.py` is not independently executable unless `src/` and `experiments/` are present.)*

- **Python:** `>=3.11` (uses `typing.Self` and `datetime.UTC`).
- **Headless dependencies:** Listed in `requirements.txt` (`requests>=2.31.0,<=2.32.4`, `numpy>=1.26.0,<=2.2.6`, `scikit-learn>=1.4.0,<=1.9.0`). Streamlit, pandas, and matplotlib are unnecessary for CLI execution.
- **Network & credentials:** Live data queries (`convert`, `history`, `compare`, `forecast`) connect over HTTPS via `FrankfurterClient` to `api.frankfurter.dev`. **No API keys, tokens, or `.env` configuration are required.** `research` and `--help` work completely offline.

---

## Financial, Statistical & Data Limitations

- **ECB Daily Reference Rates Only:** Frankfurter publishes European Central Bank reference fixings around 16:00 CET on ESCB working days. Rates are **not** live intraday forex feeds, tradable quotes, or bid/ask spreads.
- **Authentic Calendar Gaps:** Weekends and ECB bank holidays contain zero observations and are never interpolated or forward-filled. Future ECB publication dates remain unknown, so **`target_date` is always `null`** rather than offset blindly by calendar days.
- **Observed vs Model-Generated Separation:** Historical statistics appear strictly under `"observed"`; model estimates appear strictly under `"model_generated"` (`null` for `convert`, `history`, `compare`, and `research`).
- **Production Default Rationale (`PersistenceForecaster`):** Across Phase 2G (`989` walk-forward folds), Phase 2I (`70/15/15` chronological test), and Phase 2K (`23` log-return and G10 cross-pair candidates), linear and regularized regressions did not clear pre-committed out-of-sample practical or statistical significance thresholds over Persistence. See `references/forecasting_methodology.md` for detailed metrics and the winner's-curse caveat on walk-forward MAE/RMSE.
- **No Financial Advice or Accuracy Guarantees:** Forecast figures summarize historical statistical baselines and regressions and must never be presented as guaranteed future exchange rates or trading recommendations.

---

## References & Supporting Files

- `references/cli_contract.md` — Detailed argument specs, JSON response schemas, and exit codes (`0`–`5`).
- `references/forecasting_methodology.md` — Walk-forward leakage safeguards and Phase 2G–2K Persistence rationale.
- `assets/example_responses.json` — Valid `schema_version: "1.0"` JSON payloads for all five commands and errors.
- `requirements.txt` — Minimal headless runtime dependencies for CLI execution.
