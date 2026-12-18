# Currency Intelligence Agent

**Understand currencies. Discover patterns. Forecast with intelligence.**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981.svg)](LICENSE)
[![Data Source: Frankfurter ECB](https://img.shields.io/badge/Data-Frankfurter%20ECB%20Reference-0EA5E9)](#limitations-and-responsible-data-interpretation)
[![Tests: 397 Offline Passing](https://img.shields.io/badge/Tests-397%20Passing-10B981)](#testing-and-ci)
[![Lint: Ruff Clean](https://img.shields.io/badge/Lint-Ruff%20Clean-10B981)](#testing-and-ci)

A production-structured foreign exchange analytics, forecasting research, and headless AI Agent Skill platform powered by European Central Bank (ECB) daily reference rates via the key-less [Frankfurter API](https://api.frankfurter.dev/v1).

---

## Overview

**Currency Intelligence Agent** pairs a resilient, tested financial domain backend ([`src/core/intelligence.py`](src/core/intelligence.py)) with two first-class delivery surfaces:

1. **Interactive Financial Analytics Terminal (`app.py`):** A four-workspace dark-mode Streamlit dashboard offering spot conversions, historical series analysis, cross-pair normalization, walk-forward model comparison, and empirical benchmark transparency.
2. **Headless JSON CLI & Portable AI Agent Skill (`agent-skill/currency-intelligence-agent/`):** A standard-library CLI outputting strict `schema_version: "1.0"` JSON envelopes for autonomous agents, packageable into a deterministic, standalone release ZIP archive without cloning the full repository.

All rate retrieval uses official **ECB daily reference fixings** (~16:00 CET on ESCB working days) without API keys, credential harvesting, synthetic holiday interpolation, or unverified black-box ML claims.

---

## Problem Statement

Typical portfolio currency scripts suffer from four engineering failures:

- **Coupled Logic & Provider Risk:** Hardcoded API keys, UI-embedded HTTP calls, and missing boundary validation around central bank weekend/holiday backfills.
- **Lookahead Leakage & Unchecked Model Claims:** Applying random k-fold splits or in-sample OLS fits to non-stationary exchange rates and deploying regressions even when they lose to naive random-walk persistence out of sample.
- **Calendar Date Fabrication:** Blindly adding `+1 day` to generate forecast labels on bank holidays or weekends.
- **Poor Agent Portability:** Requiring LLM agents to scrape Streamlit UIs or manage fragile repo paths and unnecessary visualization packages (`streamlit`, `pandas`, `matplotlib`) in headless runtimes.

This repository addresses every one of these gaps with strict separation of concerns, chronological anti-leakage guarantees, honest negative experimental reporting, and clean CLI/ZIP isolation.

---

## Key Features

- **Key-Less ECB Reference Conversion:** Exact, unrounded currency conversion and inverse-rate calculation with strict input validation (`>= 0`, finite values, ISO 4217 3-letter normalization).
- **Boundary-Hardened Historical Analytics:** Chronological retrieval via `HistoricalRateService` (stripping prior weekend/holiday API backfills), descriptive statistics (`min`/`max`/`mean`, period delta), trend direction, and daily log-return sample volatility (`ddof=1`).
- **Multi-Pair Comparison & Watchlist:** Cross-pair Base=100 relative performance series and 14-day latest-vs-previous reference snapshots resilient to single-pair API failures.
- **Walk-Forward Validation Engine:** Expanding-window validation (`min_train_size=10`, deep-copied per-fold estimators, fold-local `StandardScaler`) across `PersistenceForecaster`, `MeanForecaster`, `LinearRegressionForecaster`, and `RidgeRegressionForecaster` (`alpha=1.0`).
- **Evidence-Driven Model Selection:** Retains **`PersistenceForecaster`** as the production default based on Phase 2G, 2I, and 2K out-of-sample evidence, requiring explicit opt-in (`--experimental-best` / dashboard toggle) to surface experimental winners, with `target_date=None` whenever future ECB publication calendars are unknown.
- **Headless AI Agent Skill & Standalone ZIP:** `agentskills.io`-compliant skill definition paired with a deterministic build script generating a ~78.9 KiB self-contained bundle tested offline outside the repository.

---

## System Architecture

Both the Streamlit terminal and the headless Agent CLI delegate identically to the shared framework-independent domain backend without duplicating analytics or forecasting code (`src/ui/__init__.py` and `src/core/__init__.py` use lazy `importlib` exports so CLI workflows never load Streamlit).

```mermaid
flowchart TD
    EXT["Frankfurter API (ECB Daily Reference Rates)"] --> API["API Layer (src/api/frankfurter.py)"]
    API --> CORE["Core Intelligence Service (src/core/intelligence.py, config, converter, history, forecasting)"]
    ML["ML and Walk-Forward Layer (src/ml/ dataset, features, models, regression, evaluation, walk_forward)"] --> CORE
    CSVS["Saved Research CSVs (experiments/phase_2g, 2i, 2k_model_comparison.csv)"] --> CORE
    CORE --> DASH["Streamlit Dashboard (app.py + src/ui/)"]
    CORE --> CLI["Headless Agent CLI (agent-skill/currency-intelligence-agent/scripts/currency_cli.py + cli_*)"]
    DASH --> WS["Four Workspaces (Overview, Market Analytics, Forecast Lab, Research Centre)"]
    CLI --> JSON_OUT["Structured JSON Responses (schema_version 1.0)"]
    JSON_OUT --> SKILL["Agent Skill Package (SKILL.md + Standalone ZIP Bundle)"]
```

---

## Technology Stack

| Layer | Technologies | Notes |
|---|---|---|
| **Runtime** | Python `>=3.11` | Uses `typing.Self` and `datetime.UTC`; CI validates on Python `3.11` |
| **HTTP & Data** | `requests`, `urllib3` | Resilient retry adapters (`429`, `5xx`), boundary filtering, zero API keys |
| **ML & Math** | `scikit-learn`, `numpy`, Python `math` | `LinearRegression`, `Ridge`, `StandardScaler`, closed-form stats & metrics |
| **Dashboard UI** | `streamlit`, `Vega-Lite`, `pandas` | Interactive dark financial terminal specs (`src/ui/charts.py`), custom theme |
| **Agent CLI & Packaging** | `argparse`, `json`, `zipfile`, `hashlib`, `ast` | 100% Python stdlib CLI orchestration and deterministic bundle assembly |
| **Quality & CI** | `pytest`, `Ruff`, GitHub Actions | `397` offline unit/integration/AppTest/security tests; zero network required |

---

## Repository Structure

```text
currency-forecast-dashboard/
├── .github/workflows/
│   └── ci.yml                               # GitHub Actions (Python 3.11 pytest + Ruff)
├── .streamlit/
│   └── config.toml                          # Dark financial theme configuration
├── agent-skill/
│   └── currency-intelligence-agent/
│       ├── SKILL.md                         # agentskills.io specification & workflow instructions
│       ├── requirements.txt                 # Minimal headless CLI deps (requests, numpy, scikit-learn)
│       ├── assets/
│       │   └── example_responses.json       # Canonical schema 1.0 JSON response samples
│       ├── references/
│       │   ├── cli_contract.md              # CLI arguments, exit codes (0-5), and JSON contract
│       │   └── forecasting_methodology.md   # Leakage prevention & Persistence default rationale
│       └── scripts/
│           ├── currency_cli.py              # Canonical CLI entrypoint
│           ├── cli_common.py                # Envelopes, bootstrapper, parsers, exception mapping
│           ├── cli_market_handlers.py       # convert, history, and compare handlers
│           ├── cli_forecast_research.py     # forecast and research handlers
│           └── build_skill_bundle.py        # Deterministic standalone release ZIP builder
├── docs/
│   ├── forecasting_service.md               # Phase 2F pipeline & metric interpretation caveats
│   ├── walk_forward_validation.md           # Chronological split & origin feature mechanics
│   └── phase_2j_forecasting_strategy_research.md
├── experiments/
│   ├── phase_2g_model_comparison.csv        # Saved walk-forward CSVs + full JSON/MD reports
│   ├── phase_2i_model_comparison.csv        # (Plus phase_2j proposal & phase_2k artifacts)
│   └── phase_2k_model_comparison.csv
├── src/
│   ├── api/frankfurter.py                   # Frankfurter API client & retry/validation rules
│   ├── core/                                # config, converter, history, forecasting, intelligence
│   ├── ml/                                  # dataset, features, models, regression, evaluation, walk_forward
│   └── ui/                                  # charts, views, theme, and backward-compatible shim
├── tests/                                   # 16 offline test suites (397 tests total)
├── .dockerignore                            # Docker build-context exclusions
├── app.py                                   # Streamlit dashboard entrypoint
├── Dockerfile                               # Production-hardened Python 3.11 container image
├── LICENSE                                  # MIT License
├── pyproject.toml                           # Package metadata & pytest options
├── requirements.txt                         # Full dashboard + backend dependencies
└── requirements-dev.txt                     # Development/test dependencies (pytest, ruff)
```

---

## Installation and Setup

**Prerequisites:** Python **`3.11+`** (`requires-python = ">=3.11"`). **No API keys, tokens, or `.env` files are needed.**

### Option 1 — Full Dashboard & Development Setup

```bash
git clone https://github.com/kamreajalam/currency-forecast-dashboard.git
cd currency-forecast-dashboard

python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

### Option 2 — Minimal Headless Agent CLI Setup

For automated agents or headless pipelines that do **not** require `streamlit`, `pandas`, or `matplotlib`:

```bash
pip install -r agent-skill/currency-intelligence-agent/requirements.txt
```

Headless dependencies installed: `requests>=2.31.0,<=2.32.4`, `numpy>=1.26.0,<=2.2.6`, and `scikit-learn>=1.4.0,<=1.9.0`.

---

## Running the Streamlit Dashboard

```bash
streamlit run app.py
```

The application loads the active ECB currency catalog cleanly on startup, caches historical/forecast calls (`@st.cache_data`), and surfaces contextual error banners rather than raw stack traces if upstream API requests time out or fail.

---

## Live Deployment

| Component | Details |
|---|---|
| **Live Dashboard URL** | https://currency-intelligence.onrender.com |
| **Deployment Platform** | Render |
| **Container Registry (Docker Hub)** | https://hub.docker.com/r/kamreajalam/currency-intelligence |
| **Containerization Platform** | Docker |
| **Docker Image & Tag** | `kamreajalam/currency-intelligence:1.0.0` (Tag: `1.0.0`) |

- **Key-Less Data Feed:** Both the live deployment and container image retrieve European Central Bank (ECB) daily reference rates via the [Frankfurter API](https://api.frankfurter.dev/v1) and do **not** require an API key, `.env` file, or private credentials.
- **Render Free-Tier Sleep Behavior:** The hosted application runs on Render's free web-service tier, which may sleep after periods of inactivity; if asleep, the initial request may pause briefly while the instance wakes cleanly.

---

## Run with Docker

Pull and run the pre-built image directly from Docker Hub without cloning the repository, binding host access strictly to localhost (`127.0.0.1`):

```bash
# Pull the published release image
docker pull kamreajalam/currency-intelligence:1.0.0

# Start the container bound to localhost only (container port remains 8501)
docker run -d --name currency-intelligence -p 127.0.0.1:8501:8501 kamreajalam/currency-intelligence:1.0.0
```

- **Browser URL:** `http://localhost:8501`
- **Health endpoint:** `http://localhost:8501/_stcore/health`
- **Stop / recreate container:**
  ```bash
  docker stop currency-intelligence
  docker rm currency-intelligence
  ```

> **Networking & Container Notes:**
> - Binding `-p 127.0.0.1:8501:8501` restricts host access to the local machine, while port `8501` (and internal `0.0.0.0` Streamlit binding) inside the container remains unchanged.
> - If a container named `currency-intelligence` already exists, stop and remove it (`docker stop currency-intelligence` then `docker rm currency-intelligence`) before creating a new one with the same name.
> - These local `-p 127.0.0.1:...` flags apply only to local Docker runs; the published Render service continues to use its existing public networking configuration.
> - Uses official ECB daily reference rates from the Frankfurter API with **no API key required**.

---

## Build Docker Image Locally

Build and run the container directly from the repository [`Dockerfile`](Dockerfile) and [`.dockerignore`](.dockerignore) (`python:3.11-slim`, unprivileged non-root `appuser`, internal `0.0.0.0` binding, dynamic `$PORT` defaulting to `8501`):

```bash
# Build the local image
docker build -t currency-intelligence:1.0.0 .

# Start the container bound to localhost only
docker run -d --name currency-intelligence -p 127.0.0.1:8501:8501 currency-intelligence:1.0.0
```

- **Browser URL:** `http://localhost:8501`
- **Health endpoint:** `http://localhost:8501/_stcore/health`
- **Stop / remove container:** Run `docker stop currency-intelligence` (and `docker rm currency-intelligence` before reusing the `--name currency-intelligence` container name).
- Preserves [`.streamlit/config.toml`](.streamlit/config.toml) dark terminal styling, bundles only runtime assets (`app.py`, `src/`, `.streamlit/`, and the three `experiments/*.csv` benchmark files), keeps container port `8501` / Render public networking unchanged, and queries ECB daily reference rates through the Frankfurter API with no API key required.

---

## Dashboard Workspaces

Interactive dark-mode financial terminal workspaces organized via top navigation ([`src/ui/views.py`](src/ui/views.py)):

1. **Overview:** Selected currency pair selector and KPI cards, interactive historical Vega-Lite area/mean chart, data-derived **Insights & Status** panel (period trend direction, `ddof=1` daily log-return volatility, model status), multi-pair **Currency Watchlist**, and **Quick Spot Converter**.
2. **Market Analytics:** Configurable lookback presets (`1M`, `3M`, `6M`, `1Y`) and custom dates, interactive historical table/chart, Base=100 multi-pair relative performance comparison (`EUR/USD`, `USD/INR`, `GBP/USD`), and full spot conversion workbench.
3. **Forecast Lab:** Expanding-window walk-forward validation monitor comparing all four models on identical origins, MAE/RMSE comparison bars, actual-vs-predicted overlay, step projections (`PersistenceForecaster` default with optional experimental inspection toggle), and explicit `target_date=None` labeling.
4. **Research Centre:** Interactive browser for frozen empirical results from Phases 2G, 2I, and 2K explaining why naive Persistence remains undefeated in production.

See [Dashboard Preview](#dashboard-preview) below for captured terminal workspace screens.

---

## Dashboard Preview

Genuine captures (`1920x1200`) of the running Streamlit dark financial terminal backed by live ECB reference rates from Frankfurter.

### Overview Dashboard

![Currency Intelligence Overview Dashboard](docs/screenshots/overview.png)

*Terminal header (`CURRENCY INTELLIGENCE`) with ECB reference-rate scope badge, top workspace selector, quick currency presets (`EUR/USD`, `USD/INR`, `GBP/USD`), synchronized Base/Quote selectors with `Swap Pair`, lookback window controls, and four summary KPI cards showing `PersistenceForecaster` as the production model.*

### Overview Analytics

![Currency Intelligence Overview Analytics and Insights Panel](docs/screenshots/overview-insights.png)

*Interactive Vega-Lite historical area chart with period-mean reference line (`Period Low`, `Period Average`, and `Period High` cards) paired with the `Insights & Status` panel separating `Calculated Observations` (trend, percentage change, `ddof=1` daily log-return volatility) from `Model-Generated` walk-forward metrics.*

### Market Analytics

![Currency Intelligence Market Analytics Workspace](docs/screenshots/market-analytics.png)

*Multi-tab `Market Analytics` workspace featuring `Single-Pair Deep Dive`, `Multi-Pair Comparison (Base=100)`, and `Currency Converter & Log` views alongside 5 descriptive summary metrics and interactive historical trend visualization.*

### Forecast Lab

![Currency Intelligence Forecast Lab Configuration and Metrics](docs/screenshots/forecast-lab.png)

*Top configuration and KPI monitor of `Forecast Lab`, showing chronological window controls, horizon slider, minimum training window input, opt-in experimental model toggle (disabled by default), `target_date=None` transparency, and `PersistenceForecaster` MAE/RMSE readouts.*

### Forecast Evaluation

![Currency Intelligence Forecast Evaluation Charts and Benchmark Table](docs/screenshots/forecast-lab-details.png)

*Visual diagnostic suite displaying recent history vs. next-step projection, 119-fold out-of-sample `Actual vs Predicted` overlay, the horizon projection table (`Next ECB Working Day (Unknown)`), the 4-model benchmark table comparing `Persistence`, `Ridge`, `LinearRegression`, and `Mean`, and the walk-forward MAE comparison bar chart.*

### Research Centre

![Currency Intelligence Research Centre Empirical Benchmarks](docs/screenshots/research-centre.png)

*Empirical evidence browser summarizing Phase 2G (`989` folds/pair), Phase 2I (`70/15/15` chronological split), and Phase 2K (`23` return-space and cross-pair models, `0/3` passing pairs) alongside interactive tabs over the saved `experiments/*.csv` benchmark tables.*

---

## Agent CLI Installation and Usage

`scripts/currency_cli.py` operates completely headlessly without touching Streamlit. Its bootstrapper ([`scripts/cli_common.py`](agent-skill/currency-intelligence-agent/scripts/cli_common.py)) detects:

- **Standalone ZIP mode** (`scripts/_backend/src/`): Run `python scripts/currency_cli.py <command> ...` from an extracted release directory (no repo clone required).
- **Repository-integrated mode**: Run `python agent-skill/currency-intelligence-agent/scripts/currency_cli.py <command> ...` from the `currency-forecast-dashboard` root.

```bash
python agent-skill/currency-intelligence-agent/scripts/currency_cli.py --help
```

---

## CLI Commands and Examples

All five commands emit formatted JSON to `stdout` and support identical flags across repository and standalone execution.

### 1. `convert` — Latest ECB Reference Conversion

```bash
python agent-skill/currency-intelligence-agent/scripts/currency_cli.py convert --amount 100 --base EUR --target USD
```

### 2. `history` — Historical Rates, Trend, and Volatility

```bash
python agent-skill/currency-intelligence-agent/scripts/currency_cli.py history --base EUR --target USD --days 90
python agent-skill/currency-intelligence-agent/scripts/currency_cli.py history --base USD --target INR --start 2026-01-01 --end 2026-03-31 --include-series
```

### 3. `compare` — Multi-Pair Summary or 14-Day Watchlist

```bash
python agent-skill/currency-intelligence-agent/scripts/currency_cli.py compare --pairs EUR/USD USD/INR GBP/USD --mode summary --days 90
python agent-skill/currency-intelligence-agent/scripts/currency_cli.py compare --mode watchlist
```

### 4. `forecast` — Walk-Forward Comparison & Next-Observation Forecast

```bash
# Production default (PersistenceForecaster)
python agent-skill/currency-intelligence-agent/scripts/currency_cli.py forecast --base EUR --target USD --days 180 --horizon 1

# Explicit experimental opt-in (uses lowest in-window MAE model at step +1)
python agent-skill/currency-intelligence-agent/scripts/currency_cli.py forecast --base GBP --target USD --days 180 --horizon 2 --min-train-size 10 --experimental-best
```

- Default behavior always returns `PersistenceForecaster` predictions regardless of slight in-window regression MAE differences.
- Experimental overrides require explicit `--experimental-best`; multi-step regression requests (`--horizon > 1`) predict step `+1` from regression and transparently fall back to Persistence carry-forward for steps `+2` onward.
- Future ECB working-day dates are unknown and preserved as `"target_date": null`.

### 5. `research` — Offline Empirical Benchmark Queries

```bash
python agent-skill/currency-intelligence-agent/scripts/currency_cli.py research --phase all --pair EUR/USD
python agent-skill/currency-intelligence-agent/scripts/currency_cli.py research --phase 2k --pair GBP/USD
```

---

## JSON Response Contract

Every command returns strict RFC 8259 JSON (`schema_version: "1.0"`) cleanly separating **`observed`** historical facts from **`model_generated`** outputs (see [`references/cli_contract.md`](agent-skill/currency-intelligence-agent/references/cli_contract.md) and [`assets/example_responses.json`](agent-skill/currency-intelligence-agent/assets/example_responses.json)):

```json
{
  "ok": true,
  "schema_version": "1.0",
  "command": "forecast",
  "data_source": "Frankfurter API (ECB daily reference rates)",
  "rate_type": "ECB daily reference rate (non-executable)",
  "observed": {
    "pair": "EUR/USD",
    "last_observation_date": "2026-11-27",
    "last_observed_rate": 1.0957,
    "historical_observations_count": 128
  },
  "model_generated": {
    "production_default_model": "PersistenceForecaster",
    "selected_model": "PersistenceForecaster",
    "target_date": null,
    "forecast_rate": 1.0957,
    "walk_forward_mae": 0.00312,
    "walk_forward_rmse": 0.00421,
    "validation_folds_count": 118,
    "forecast_steps": [
      {
        "step": 1,
        "label": "Next Obs +1",
        "target_date": null,
        "predicted_rate": 1.0957,
        "model_name": "PersistenceForecaster"
      }
    ]
  },
  "limitations": [
    "Future ECB publication dates are unknown due to holidays/non-trading calendars; target_date is preserved as null rather than fabricated."
  ]
}
```

- For `convert`, `history`, `compare`, and `research`, `"model_generated"` is always `null`.
- Errors emit `"ok": false` with structured `"error": {"code", "type", "message", "exit_code"}` and zero stack traces.

### Deterministic Exit Codes

| Exit Code | Error Codes | Cause |
| :---: | :--- | :--- |
| `0` | — | Command succeeded (`ok: true`) |
| `1` | `UNEXPECTED_ERROR` | Unexpected runtime failure safely trapped as JSON |
| `2` | `INVALID_ARGUMENT`, `INVALID_DATE_RANGE` | Bad flags/numeric bounds, malformed pair, strict `YYYY-MM-DD` error, `start > end`, identical currencies |
| `3` | `INVALID_CURRENCY`, `UNSUPPORTED_CURRENCY` | Malformed non-3-letter ISO code or currency unsupported by Frankfurter/ECB |
| `4` | `INSUFFICIENT_DATA`, `FORECASTING_ERROR` | Empty series, insufficient observations for `min_train_size`/lookback, missing benchmark CSVs |
| `5` | `API_CONNECTION_ERROR`, `API_HTTP_ERROR`, `API_RESPONSE_ERROR`, `HISTORICAL_DATA_ERROR` | Network outage, timeout, HTTP status failure, malformed provider response |

---

## Forecasting Methodology

- **Chronological Ordering & Missing Gaps:** Observations arrive in monotonic date order; weekends and ECB bank holidays are never interpolated or forward-filled ([`docs/walk_forward_validation.md`](docs/walk_forward_validation.md)).
- **Causal Feature Engineering (`lookback=3`):** Supervised models (`LinearRegressionForecaster`, `RidgeRegressionForecaster`) compute seven backward-looking features (`lag_1`, `lag_2`, `lag_3`, `rolling_mean_3`, `rolling_std_3` `ddof=1`, `rate_change`, `rate_pct_change`).
- **Expanding-Window Anti-Leakage:** Each walk-forward fold fits `StandardScaler` and estimator parameters strictly inside observations `< target_date`, deep-copying models across folds and constructing final next-step inputs via `build_next_step_features()`.
- **Model Selection Policy:** Evaluates identical out-of-sample target dates by `MAE` -> `RMSE` tie-breaker -> candidate order ([`docs/forecasting_service.md`](docs/forecasting_service.md)). Reported walk-forward metrics compare candidates on historical windows and reflect in-window benchmark comparison rather than independent future confidence bands.

---

## Experimental Research: Phase 2G, 2I, and 2K

Three rigorous experiments evaluated authentic daily ECB reference series (**`2023-01-02` to `2026-11-27`**, **`999` observations per pair** on **EUR/USD**, **USD/INR**, and **GBP/USD**, skipping `406` weekend days and `21` ECB holidays without synthetic filling).

| Phase | Design & Sample | Key Candidate Scope | Summary Outcome vs Persistence |
|---|---|---|---|
| **[Phase 2G](experiments/phase_2g_report.md)** | Full walk-forward evaluation (`989` folds, `min_train_size=10`, raw levels) | Persistence, Mean, Linear Regression, Ridge (`alpha=1.0`) | OLS & Ridge degraded MAE by `-1.45%` to `-4.38%` and RMSE by `-2.29%` to `-7.16%`; Mean degraded `-835.62%` to `-2153.41%` MAE. |
| **[Phase 2I](experiments/phase_2i_report.md)** | Chronological `70/15/15` split (`699` train, `150` val, `150` untouched test) | Persistence, Mean, Linear Regression, Ridge (`alpha=1.0`) | `EUR/USD`: Persistence won both splits (`0.002690` test MAE). `USD/INR`: Ridge won val (`+0.31%` MAE) then lost test (`-3.12%` MAE, `-2.19%` RMSE). `GBP/USD`: Ridge gained `+0.96%` MAE (`+0.0005%` RMSE). |
| **[Phase 2K](experiments/phase_2k_report.md)** | Stationary log-return & G10 cross-pair evaluation (`23` candidates, `150` val, `150` untouched test) | Zero-return Persistence, rolling mean/median, simple/shrinkage drift, level smoothers, ElasticNet, cross-pair Ridge + continuity controls | Return formulation fixed `MeanForecaster` blowups, but **`0/3` pairs passed** the pre-committed acceptance bar (`>= +2.0%` MAE & `>= +0.5%` RMSE with Diebold–Mariano / Clark–West `p < 0.05`). On `USD/INR`, validation-selected `ReturnElasticNet` reverted from `+0.80%` val MAE to `-0.66%` test MAE. **$H_0$ retained.** |

---

## Why `PersistenceForecaster` Remains the Production Default

In institutional and ML engineering practice, a negative empirical result is as valuable as a positive one:

- Near-martingale daily central bank fixings show very weak linear autoregressive signal relative to daily return noise (Meese–Rogoff benchmark behavior).
- Marginal validation wins (e.g., `USD/INR` `+0.31%` in Phase 2I or `+0.80%` in Phase 2K) reflected regime/validation overfitting that reversed on untouched final test periods.
- Retaining `PersistenceForecaster` prevents adding unnecessary parameter variance and misleading confidence to downstream consumers while keeping experimental comparison transparently reproducible via `--experimental-best` and the `research` command.

---

## Agent Skill Architecture and Integration

[`agent-skill/currency-intelligence-agent/SKILL.md`](agent-skill/currency-intelligence-agent/SKILL.md) conforms to the [Agent Skills specification](https://agentskills.io/specification) (`name`, trigger-focused `description <= 1024`, `license: MIT`, `compatibility <= 500`, string `metadata`), progressively disclosing full contracts into:

- [`references/cli_contract.md`](agent-skill/currency-intelligence-agent/references/cli_contract.md) — Subcommands, arguments, schema `1.0`, and exit codes `0–5`.
- [`references/forecasting_methodology.md`](agent-skill/currency-intelligence-agent/references/forecasting_methodology.md) — Leakage rules and empirical benchmark summary.
- [`assets/example_responses.json`](agent-skill/currency-intelligence-agent/assets/example_responses.json) — Validated JSON examples for all five subcommands and error responses.

Every script under `scripts/` passes automated AST security verification ([`tests/test_skill_package.py`](tests/test_skill_package.py)): no hardcoded local paths, no credentials, no `os`, `subprocess`, `.environ`, `eval`, `exec`, `shell=True`, or Streamlit imports.

---

## Standalone ZIP Distribution

[`build_skill_bundle.py`](agent-skill/currency-intelligence-agent/scripts/build_skill_bundle.py) compiles a bit-deterministic standalone ZIP archive directly from the repository's single source of truth (no duplicated code stored in Git):

```bash
python agent-skill/currency-intelligence-agent/scripts/build_skill_bundle.py
```

Generates gitignored `dist/currency-intelligence-agent-1.0.0.zip` (`29` entries, `272,724` bytes uncompressed, `80,826` bytes compressed, deterministic `SHA-256: f3326e23a2b714abf91a51da2afa8c741fde41fe7932c049431a6e4f1d9a8da7`) containing:

- `LICENSE` (copied from repository root MIT License), `SKILL.md`, `requirements.txt`, `assets/`, `references/`
- Four modular CLI scripts (`currency_cli.py`, `cli_common.py`, `cli_market_handlers.py`, `cli_forecast_research.py`, each `<= 14 KB`)
- `scripts/_backend/src/` (`api/`, `core/`, `ml/` — `16` pure-source Python files; `src/ui/` and `app.py` excluded)
- `scripts/_backend/experiments/` (strictly the three runtime CSVs: `phase_2g`, `phase_2i`, `phase_2k`; markdown/JSON dumps excluded)

*Deliverable versioning note:* [`pyproject.toml`](pyproject.toml) tracks the Python repository/dashboard project at version `0.1.0`, whereas [`SKILL.md`](agent-skill/currency-intelligence-agent/SKILL.md) versions the standalone Agent Skill bundle deliverable (`currency-intelligence-agent-1.0.0.zip`) independently at `1.0.0`.

### Post-Extraction Execution (Outside Original Repository)

```bash
unzip currency-intelligence-agent-1.0.0.zip
cd currency-intelligence-agent
python -m venv .venv
# Activate .venv, then install ONLY headless dependencies:
python -m pip install --upgrade pip
pip install -r requirements.txt

python scripts/currency_cli.py research --phase all
```

---

## Testing and CI

- **Offline Test Suite (`397` tests across `16` modules):** Verified completely offline with external network connections blocked — covering API retries, boundary filtering, dataset immutability, feature/origin parity, walk-forward isolation, `ForecastingService`, Streamlit `AppTest` navigation/error handling, modular CLI execution, Agent Skill spec/AST security, deterministic ZIP builds, and standalone external extraction checks.
- **GitHub Actions CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)):** Runs on `ubuntu-latest` with Python `3.11` on pushes to `main` and `feature/currency-intelligence-agent` and pull requests targeting `main`.

```bash
python -m pytest -v
python -m ruff check src tests app.py agent-skill/currency-intelligence-agent/scripts
```

---

## Limitations and Responsible Data Interpretation

- **Reference Rates Only (Not Live Quotes):** Frankfurter supplies daily European Central Bank reference fixings (~16:00 CET on bank working days), **not** real-time executable forex ticks or bid/ask spreads.
- **Not a Trading System:** This project is an engineering and quantitative evaluation platform; it does **not** execute trades, guarantee forecasting accuracy, or provide financial/investment advice.
- **Authentic Calendar Gaps:** Missing weekend and holiday observations are never interpolated, and next-step forecasts leave `target_date: null`.
- **Historical Metric Scope:** Walk-forward MAE/RMSE measure historical in-window comparative errors and do not represent future return guarantees.

---

## Roadmap

- Optionally separate UI dependencies (`streamlit`, `pandas`, `matplotlib`) into `[project.optional-dependencies]` in `pyproject.toml` if standalone `pip install` distribution of core Python libraries is published to PyPI.
- Submit the standalone bundle (`dist/currency-intelligence-agent-<version>.zip`) through Agensi marketplace publishing review once creator-portal metadata is finalized.
- Explore licensed, vintage-clean public central-bank macroeconomic indicators (e.g., ECB/BIS SDMX series with strict release-lag alignment) under controlled experimental phases.

---

## License

Released under the **MIT License** — see [`LICENSE`](LICENSE) for full text (`Copyright (c) 2026 Md Kamreaj Alam`).
