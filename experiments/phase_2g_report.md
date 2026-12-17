# Phase 2G Experiment Report: Real-World Forecasting Evaluation

**Experiment Status:** Completed (with primary `2023-01-01` client date-boundary failure recorded and diagnostic `2023-01-02` benchmark completed)  
**Repository:** `C:\Users\DELL\currency-forecast-dashboard`  
**Branch:** `feature/currency-intelligence-agent`  
**Execution Timestamp (UTC):** `2026-11-27T19:06:10.530864+00:00`  
**Execution Timestamp (Local):** `2026-11-28T00:36:10.530866+05:30`  

---

## 1. Executive Summary

This experiment evaluated the unmodified `ForecastingService` pipeline (`src/core/forecasting.py`) on actual daily European Central Bank (ECB) reference exchange rates retrieved from the live Frankfurter API across three major currency pairs: **EUR/USD**, **USD/INR**, and **GBP/USD**.

### Key Findings

1. **Critical Real-World API Integration Failure Exposed (`2023-01-01` Start Date):**
   When requesting `start_date="2023-01-01"` (a Sunday) through `"2026-11-27"`, Frankfurter's range endpoint (`/v1/2023-01-01..2026-11-27`) automatically includes the prior ECB business day (`2022-12-30`, Friday) as the rate effective on `2023-01-01`. Because unmodified `FrankfurterClient` (`src/api/frankfurter.py:239-242`) and `HistoricalRateService` (`src/core/history.py:155-159`) strictly reject any observation earlier than `requested_start_date`, **all three currency pairs failed immediately with `FrankfurterResponseError`** under the exact `2023-01-01` request. In accordance with Phase 2G rules, `src/` and `tests/` were left unmodified and all three failures were recorded transparently.
2. **Diagnostic Benchmark from First 2023 Business Day (`2023-01-02` to `2026-11-27`):**
   Executing unmodified `ForecastingService` from Monday `2023-01-02` (the first ECB publication date of 2023) to `2026-11-27` retrieved **999 historical observations** per pair and executed **989 chronological expanding-window walk-forward folds** per model without modification or data fabrication.
3. **Empirical Result — Regression Models Did Not Outperform Persistence:**
   Across all three currency pairs (`EUR/USD`, `USD/INR`, `GBP/USD`), **neither `LinearRegressionForecaster` nor `RidgeRegressionForecaster` (`alpha=1.0`) improved upon the naive `PersistenceForecaster` baseline**:
   - Regression MAE was **1.45% to 4.38% worse** than Persistence.
   - Regression RMSE was **2.29% to 7.16% worse** than Persistence.
   - L2 regularization (`RidgeRegressionForecaster`) consistently reduced error relative to unregularized OLS (`LinearRegressionForecaster`), though it still lagged Persistence.
   - `MeanForecaster` performed substantially worse (`-835%` to `-2153%` MAE) because expanding historical means lag multi-year structural trends (`USD/INR`: `82.78 -> 93.00`, `GBP/USD`: `1.2053 -> 1.3122`).
   - Consequently, `ForecastingService` selected `PersistenceForecaster` as the winning model for all three pairs.

---

## 2. Experiment Configuration & Reproducibility Environment

### Runtime Environment
- **Python Version:** `3.13.1` (`3.13.1 (tags/v3.13.1:0671451, Dec 3 2024, 19:06:28) [MSC v.1942 64 bit (AMD64)]`)
- **Platform:** `Windows-11-10.0.22631-SP0`
- **Relevant Dependencies:**
  - `requests`: `2.32.4`
  - `numpy`: `2.2.6`
  - `pandas`: `2.3.1`
  - `scikit-learn`: `1.9.0`
  - `matplotlib`: `3.10.7`
  - `streamlit`: `1.62.0`
  - `pytest`: `9.1.1`
  - `ruff`: `0.16.9`

### Data Source Configuration
- **Provider:** Frankfurter API (European Central Bank daily reference rates)
- **Base URL:** `https://api.frankfurter.dev/v1` (no API credentials/secrets required)
- **Client Parameters:** `timeout=10.0s`, `max_retries=3`, `backoff_factor=0.5`
- **Note on Rates:** Frankfurter provides ECB daily reference rates fixed around ~16:00 CET on ECB bank working days, not intraday executable quotes. Weekends and bank holidays are absent and never fabricated.

### Walk-Forward & Feature Engineering Configuration
- **Validation Method:** Expanding-window chronological walk-forward validation (`compare_models_walk_forward`)
- **Minimum Training Window (`min_train_size`):** `10` observations
- **Step Size (`step_size`):** `1` observation per fold
- **Forecast Horizon (`horizon`):** `1` step ahead (immediate next available ECB observation)
- **Feature Lookback (`lookback`):** `3` observations
- **Engineered Features (7):** `lag_1`, `lag_2`, `lag_3`, `rolling_mean_3`, `rolling_std_3`, `rate_change`, `rate_pct_change`
- **Feature Scaling:** `StandardScaler` fitted strictly on training rows within each fold and during final refitting
- **Selection Policy:** Primary: lowest walk-forward MAE; Secondary: lowest walk-forward RMSE; Tertiary: deterministic evaluation order

### Model Configurations Evaluated
1. `PersistenceForecaster` (Baseline): Carries forward the most recent training observation ($\hat{y}_{t+1} = y_t$).
2. `MeanForecaster` (Baseline): Predicts the arithmetic mean of all training observations up to origin ($\hat{y}_{t+1} = \frac{1}{t}\sum_{i=1}^t y_i$).
3. `LinearRegressionForecaster` (`scikit-learn` `LinearRegression`, `fit_intercept=True`, `StandardScaler`, `lookback=3`).
4. `RidgeRegressionForecaster` (`scikit-learn` `Ridge`, `alpha=1.0`, `fit_intercept=True`, `StandardScaler`, `lookback=3`).

---

## 3. Primary Run Failure Report (`start_date = 2023-01-01`)

When executed using the unmodified architecture with the exact requested `start_date="2023-01-01"` and `end_date="2026-11-27"`:

| Currency Pair | Requested Range | Outcome | Exception Type | Failure Reason |
| :--- | :--- | :--- | :--- | :--- |
| **EUR/USD** | `2023-01-01` .. `2026-11-27` | Failed | `FrankfurterResponseError` | `Historical response contains date '2022-12-30' outside the requested range [2023-01-01..2026-11-27].` |
| **USD/INR** | `2023-01-01` .. `2026-11-27` | Failed | `FrankfurterResponseError` | `Historical response contains date '2022-12-30' outside the requested range [2023-01-01..2026-11-27].` |
| **GBP/USD** | `2023-01-01` .. `2026-11-27` | Failed | `FrankfurterResponseError` | `Historical response contains date '2022-12-30' outside the requested range [2023-01-01..2026-11-27].` |

**Root Cause:** Because January 1, 2023 was a Sunday, Frankfurter returned `start_date: "2022-12-30"` (Friday) as its first observation inside `rates`. Both `src/api/frankfurter.py:239-242` and `src/core/history.py:155-159` reject observations strictly earlier than the caller's `start_date`. No results were fabricated for this run.

---

## 4. Diagnostic Benchmark Results (`start_date = 2023-01-02`)

Because `2023-01-01` had no ECB publication, starting on Monday `2023-01-02` retrieves the exact complete set of 2023–2026 ECB publications (`999` daily reference observations per pair) through unmodified `ForecastingService`.

### 4.1 Data Retrieval & Validation Window Summary

| Currency Pair | Requested Range | Actual First Date | Actual Last Date | First Rate | Last Rate | Total Observations | Validation Folds | First Fold Target | Last Fold Target |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EUR/USD** | `2023-01-02` .. `2026-11-27` | `2023-01-02` | `2026-11-27` | `1.0683` | `1.0957` | `999` | `989` | `2023-01-16` | `2026-11-27` |
| **USD/INR** | `2023-01-02` .. `2026-11-27` | `2023-01-02` | `2026-11-27` | `82.7800` | `93.0000` | `999` | `989` | `2023-01-16` | `2026-11-27` |
| **GBP/USD** | `2023-01-02` .. `2026-11-27` | `2023-01-02` | `2026-11-27` | `1.2053` | `1.3122` | `999` | `989` | `2023-01-16` | `2026-11-27` |

---

### 4.2 Walk-Forward Model Comparison Tables

Formula applied:  
$$\text{Improvement (\%)} = \frac{\text{Persistence metric} - \text{Model metric}}{\text{Persistence metric}} \times 100$$

*(Positive = better than Persistence; Negative = worse than Persistence; `0.0000%` = equal to Persistence)*

#### Pair 1: EUR/USD

| Currency pair | Model name | MAE | RMSE | Number of validation folds | MAE improvement relative to Persistence (%) | RMSE improvement relative to Persistence (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| EUR/USD | **PersistenceForecaster** *(Selected)* | `0.00344722` | `0.00473017` | `989` | `0.000000%` | `0.000000%` |
| EUR/USD | MeanForecaster | `0.03319237` | `0.04274637` | `989` | `-862.873676%` | `-803.697114%` |
| EUR/USD | LinearRegressionForecaster | `0.00355587` | `0.00494301` | `989` | `-3.151917%` | `-4.499634%` |
| EUR/USD | RidgeRegressionForecaster | `0.00349716` | `0.00484016` | `989` | `-1.448859%` | `-2.325354%` |

#### Pair 2: USD/INR

| Currency pair | Model name | MAE | RMSE | Number of validation folds | MAE improvement relative to Persistence (%) | RMSE improvement relative to Persistence (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| USD/INR | **PersistenceForecaster** *(Selected)* | `0.14286148` | `0.21719114` | `989` | `0.000000%` | `0.000000%` |
| USD/INR | MeanForecaster | `3.21925253` | `4.60419062` | `989` | `-2153.408416%` | `-2019.879564%` |
| USD/INR | LinearRegressionForecaster | `0.14911656` | `0.22606663` | `989` | `-4.378423%` | `-4.086485%` |
| USD/INR | RidgeRegressionForecaster | `0.14714653` | `0.22217152` | `989` | `-2.999445%` | `-2.293087%` |

#### Pair 3: GBP/USD

| Currency pair | Model name | MAE | RMSE | Number of validation folds | MAE improvement relative to Persistence (%) | RMSE improvement relative to Persistence (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| GBP/USD | **PersistenceForecaster** *(Selected)* | `0.00424772` | `0.00570387` | `989` | `0.000000%` | `0.000000%` |
| GBP/USD | MeanForecaster | `0.03974273` | `0.04655563` | `989` | `-835.623936%` | `-716.211176%` |
| GBP/USD | LinearRegressionForecaster | `0.00440717` | `0.00611235` | `989` | `-3.753700%` | `-7.161441%` |
| GBP/USD | RidgeRegressionForecaster | `0.00435914` | `0.00588189` | `989` | `-2.623046%` | `-3.120970%` |

---

### 4.3 Forecast Summary (1-Step Next ECB Observation)

| Currency Pair | Selected Model | Last Observation Date | Last Observed Rate | Forecast Rate | Target Date | Predicted % Change | Walk-Forward MAE | Walk-Forward RMSE | Folds |
| :--- | :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **EUR/USD** | `PersistenceForecaster` | `2026-11-27` | `1.0957` | `1.0957` | `Unknown (None)` | `+0.0000%` | `0.00344722` | `0.00473017` | `989` |
| **USD/INR** | `PersistenceForecaster` | `2026-11-27` | `93.0000` | `93.0000` | `Unknown (None)` | `+0.0000%` | `0.14286148` | `0.21719114` | `989` |
| **GBP/USD** | `PersistenceForecaster` | `2026-11-27` | `1.3122` | `1.3122` | `Unknown (None)` | `+0.0000%` | `0.00424772` | `0.00570387` | `989` |

*Note: `ForecastResult.target_date` is `None` for every pair, representing the unknown next ECB business day without fabricating weekend or holiday calendar dates.*

---

## 5. Statistical Interpretation & Limitations

> [!IMPORTANT]
> **Walk-Forward Metrics Caveat:**
> The same walk-forward results are used for selecting the best model and reporting its validation metrics (`walk_forward_mae`, `walk_forward_rmse`). These metrics are useful for comparing candidate models over identical historical origins, **but they are not an independent unbiased estimate of the selected model's future performance**. Selecting the minimum-error candidate across a finite validation period introduces model-selection bias.

### Scientific & Operational Limitations
1. **Random Walk Dominance in Daily FX:** Consistent with empirical exchange-rate literature, short-horizon daily FX movements closely resemble a martingale / random walk process. Univariate linear and Ridge regression models trained on 3-step lag/rolling price features failed to beat `PersistenceForecaster` on out-of-sample error (`-1.45%` to `-4.38%` MAE loss), demonstrating that added model complexity does not guarantee superior accuracy.
2. **Small Initial Fold Instability in Regression:** Walk-forward evaluation starts at `min_train_size=10` (only `7` regression rows after `lookback=3`), so early OLS folds have low degrees of freedom relative to 7 features. While `RidgeRegressionForecaster` (`alpha=1.0`) mitigated this instability relative to unregularized OLS, neither outperformed Persistence.
3. **Reference Rates vs. Executable Markets:** Frankfurter supplies indicative ECB daily fixing reference rates, not real-time bid/ask spreads or executable trading quotes. This system does not claim live trading prediction capability, guaranteed forecasting accuracy, or that historical backtest errors predict future performance.
4. **Client Range Boundary Handling Bug:** Frankfurter's weekend carry-back behavior (`2022-12-30` returned for Sunday `2023-01-01`) breaks strict `[start_date..end_date]` containment checks in `src/api/frankfurter.py` and `src/core/history.py`. Addressing this gracefully (either filtering/accepting effective `start_date` or documenting first-business-day semantics) is recommended in a dedicated fix phase before production UI integration.

---

## 6. Reproducibility Instructions

To reproduce the unmodified `ForecastingService` benchmark run on Python `3.13.1` with live Frankfurter data (`2023-01-02` to current UTC date):

```python
from datetime import datetime, timezone
from src.core.forecasting import ForecastingService

service = ForecastingService()
end_date = datetime.now(timezone.utc).date().isoformat()

for src, tgt in [("EUR", "USD"), ("USD", "INR"), ("GBP", "USD")]:
    res = service.forecast_currency_pair(
        source_currency=src,
        target_currency=tgt,
        start_date="2023-01-02",
        end_date=end_date,
    )
    print(src, tgt, res.selected_model_name, res.walk_forward_mae, res.walk_forward_rmse, res.forecast_rate)
```

---

## 7. Experiment Artifacts

1. [experiments/phase_2g_results.json](file:///C:/Users/DELL/currency-forecast-dashboard/experiments/phase_2g_results.json) — Complete structured JSON payload containing environment metadata, failure trace for `2023-01-01`, and exact per-model metrics and forecast summaries for `2023-01-02`.
2. [experiments/phase_2g_model_comparison.csv](file:///C:/Users/DELL/currency-forecast-dashboard/experiments/phase_2g_model_comparison.csv) — Flat comparison table with all 7 required columns across all 3 pairs and 4 models.
3. [experiments/phase_2g_report.md](file:///C:/Users/DELL/currency-forecast-dashboard/experiments/phase_2g_report.md) — Human-readable technical experiment report.
