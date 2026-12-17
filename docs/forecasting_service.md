# Forecasting Service and Model Comparison Pipeline (Phase 2F)

## 1. Overview

The `ForecastingService` (`src/core/forecasting.py`) serves as the central orchestration engine of the Currency Intelligence Agent. It coordinates the end-to-end forecasting pipeline by bridging historical exchange rate retrieval, data preparation, out-of-sample expanding-window walk-forward validation, automated model selection, final model refitting, and single-step-ahead exchange rate forecasting.

The service guarantees:
- **Zero Lookahead Leakage**: Models are selected solely based on out-of-sample walk-forward validation metrics, never in-sample training loss.
- **Strict Chronological Integrity**: Time-series order is preserved; observations are never shuffled.
- **Authentic Trading Calendar Handling**: Missing observations (weekends, central bank holidays) are never fabricated or linearly interpolated. The forecast target represents the *next available European Central Bank (ECB) observation*, leaving `target_date=None` to avoid date fabrication.
- **Deterministic and Transparent Model Selection**: A hierarchical decision policy evaluates Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and deterministic registration order.
- **Immutable Results**: Returns a deeply frozen `ForecastResult` dataclass with complete auditability over all evaluated walk-forward folds and comparative model rankings.

---

## 2. End-to-End Orchestration Architecture

```
[Frankfurter API / Client]
             │
             ▼
[HistoricalRateService] ──> HistoricalRateSeries
             │
             ▼
[prepare_time_series_dataset] ──> TimeSeriesDataset (Dates & Rates)
             │
             ▼
[compare_models_walk_forward] ──> WalkForwardComparison
  ├─ PersistenceForecaster
  ├─ MeanForecaster
  ├─ LinearRegressionForecaster
  └─ RidgeRegressionForecaster (alpha=1.0)
             │
             ▼
[select_best_model] ──> Winning Model Identification
  1. Lowest Out-of-Sample MAE
  2. Lowest Out-of-Sample RMSE (tie-breaker)
  3. Deterministic candidate order (tie-breaker)
             │
             ▼
[fit_and_forecast_final_model] ──> Refit Winning Model on ALL Available Historical Data
  ├─ If Baseline: Fit on TimeSeriesDataset -> predict(horizon=1)
  └─ If Regression: Fit on FeatureDataset -> predict([build_next_step_features(...)])
             │
             ▼
[ForecastResult] (Immutable frozen dataclass)
  ├─ Selected Model & Walk-Forward Metrics (MAE, RMSE)
  ├─ Model Comparison Breakdown
  ├─ Next-Step Predicted Rate & Percentage Change
  └─ Historical Origin Metadata (last_observation_date, last_observed_rate)
```

---

## 3. Model Selection Hierarchy

Model selection is strictly based on walk-forward out-of-sample performance over identical historical evaluation folds. In-sample training errors ($R^2$ or training residuals) are never consulted.

### Selection Rules:
1. **Primary Metric (MAE)**:
   The model achieving the lowest Mean Absolute Error across all evaluated folds is selected:
   $$\text{MAE} = \frac{1}{K} \sum_{k=1}^K |y_k - \hat{y}_k|$$
2. **Secondary Metric (RMSE)**:
   If two or more models tie on MAE, the model with the lower Root Mean Squared Error is selected, penalizing larger individual forecast deviations:
   $$\text{RMSE} = \sqrt{\frac{1}{K} \sum_{k=1}^K (y_k - \hat{y}_k)^2}$$
3. **Deterministic Order**:
   If both MAE and RMSE are mathematically equivalent, Python's stable `min()` algorithm selects the first model encountered in the candidate sequence, ensuring 100% deterministic reproducibility.

### 3.1 Metric Interpretation & Estimation Caveat

> [!NOTE]
> The same walk-forward results are used for model selection and reporting the selected model's validation metrics. These metrics are useful for comparing candidate models but are not an independent unbiased estimate of the selected model's future performance.
>
> In practice, selecting the best-performing model over a historical evaluation window introduces selection optimization (winner's curse). The reported MAE and RMSE reflect historical benchmark superiority across competing models rather than a true out-of-sample prediction confidence band.

---

## 4. Final Model Fitting and Forecast Generation

Once the winning model is selected via walk-forward validation, it is refit across **all** historical observations available up to the forecast origin ($t = N-1$):

### A. Baseline Models (`PersistenceForecaster`, `MeanForecaster`)
- **PersistenceForecaster**: Fits on the complete `TimeSeriesDataset`. The next-step prediction carries forward the latest observed rate $y_{N-1}$.
- **MeanForecaster**: Fits on the complete `TimeSeriesDataset`. The next-step prediction is the arithmetic mean of all $N$ rates: $\frac{1}{N}\sum_{i=0}^{N-1} y_i$.

### B. Supervised Regression Models (`LinearRegressionForecaster`, `RidgeRegressionForecaster`)
1. **Feature Engineering**: `build_feature_dataset(dataset, lookback=3)` constructs supervised feature rows for targets $y_3, \dots, y_{N-1}$.
2. **Feature Scaling**: The model's internal `StandardScaler` fits strictly on the $N-3$ training feature rows. No future data is accessible.
3. **Estimator Fitting**: OLS or Ridge ($L_2$, $\alpha=1.0$) fits weights on the scaled feature matrix and targets.
4. **Next-Step Feature Construction**: `build_next_step_features(dataset, lookback=3)` extracts features from the latest three observations $(y_{N-3}, y_{N-2}, y_{N-1})$ representing the state at the forecast origin.
5. **Prediction**: The fitted scaler normalizes the single next-step feature vector, and the regression estimator predicts the out-of-sample rate for observation $N$.

---

## 5. Calendar and Date Integrity

Central foreign exchange reference rates published by the European Central Bank (via Frankfurter) follow official TARGET2 / ESCB operating days:
- Rates are published at approximately 16:00 CET on bank working days only.
- Weekends, New Year's Day, Good Friday, Easter Monday, Labour Day, Christmas Day, and Boxing Day have no rate publications.
- Adding $+1$ calendar day (`date + timedelta(days=1)`) would erroneously date forecasts on non-trading days (Saturdays, Sundays, holidays).
- The forecasting service explicitly tracks:
  - `last_observation_date`: The exact date of the latest known rate $y_{N-1}$.
  - `target_date = None`: Explicitly indicating the forecast pertains to the *immediate next official ECB publication day*, without fabricating dates.

---

## 6. Data Structures and API

### `ForecastResult`
An immutable frozen dataclass containing:
- `source_currency`: e.g., `"EUR"`
- `target_currency`: e.g., `"USD"`
- `last_observation_date`: `date` of the forecast origin
- `last_observed_rate`: Float rate at the forecast origin
- `forecast_rate`: Predicted exchange rate
- `selected_model_name`: Winning model name
- `walk_forward_mae`: Out-of-sample MAE
- `walk_forward_rmse`: Out-of-sample RMSE
- `model_comparison`: `WalkForwardComparison` with all model fold breakdowns
- `historical_observations_count`: Number of historical observations ($N$)
- `validation_folds_count`: Number of walk-forward folds evaluated
- `forecast_horizon`: Always `1` (one-step ahead)
- `target_date`: `None`
- `warning_message`: Optional warning (e.g. low fold count when $< 5$)

#### Convenience Properties:
- `predicted_change`: `forecast_rate - last_observed_rate`
- `predicted_pct_change`: Percentage change relative to `last_observed_rate`
- `to_dict()`: Serializes result to a JSON-ready Python dictionary.

---

## 7. Exception Handling

| Exception | Base Class | Trigger Condition |
| :--- | :--- | :--- |
| `ForecastingError` | `Exception` | Base exception for all forecasting service errors. |
| `InsufficientObservationsError` | `ForecastingError`, `InsufficientDataError` | Total observations $< \text{min\_train\_size} + 1$. |
| `ModelSelectionError` | `ForecastingError` | Model comparison is empty or cannot select a winner. |
| `EmptyHistoricalDataError` | `HistoricalDataError`, `ValueError` | API returns zero observations for the requested period (propagated without masking). |
| `FrankfurterConnectionError` | `FrankfurterClientError` | Remote API network timeout or DNS failure (propagated). |
| `FrankfurterAPIError` | `FrankfurterClientError` | Remote API returns an HTTP error code (propagated). |

---

## 8. Usage Example

```python
from datetime import date
from src.core.forecasting import ForecastingService

# Initialize service (uses default Frankfurter API client)
service = ForecastingService()

# Generate forecast and model comparison
result = service.forecast_currency_pair(
    source_currency="EUR",
    target_currency="USD",
    start_date=date(2025, 1, 1),
    end_date=date(2025, 2, 1),
    min_train_size=10,
    step_size=1,
)

print(f"Selected Model: {result.selected_model_name}")
print(f"Out-of-sample MAE: {result.walk_forward_mae:.5f}")
print(f"Last observed rate ({result.last_observation_date}): {result.last_observed_rate:.4f}")
print(f"Forecasted next rate: {result.forecast_rate:.4f} ({result.predicted_pct_change:+.2f}%)")

# Compare all evaluated models
for summary in result.model_comparison.summary():
    print(f" - {summary['model_name']}: MAE={summary['mae']:.5f}, RMSE={summary['rmse']:.5f}")
```
