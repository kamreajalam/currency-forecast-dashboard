# Forecasting Methodology & Production Default Rationale

This reference summarizes the forecasting architecture, evaluation discipline, and empirical findings across Phases 2G, 2I, and 2K that govern the **Currency Intelligence Agent** skill.

---

## 1. Executive Conclusion: Why Persistence Remains Default

Across three structured empirical evaluations spanning `EUR/USD`, `USD/INR`, and `GBP/USD` using historical daily European Central Bank (ECB) reference-rate series, **no supervised univariate regression, log-return, or cross-pair candidate reliably outperformed the naive `PersistenceForecaster` baseline on untouched out-of-sample data**.

Accordingly, **`PersistenceForecaster`** (next-day forecast equal to the most recent observed reference rate, equivalent to zero predicted log-return) remains the verified production default. Do not claim proven predictive superiority for linear regression, Ridge regression, or experimental return-space models over Persistence.

---

## 2. Empirical Research Summary (Phases 2G, 2I, and 2K)

Full numeric tables for every currency pair and candidate model are bundled alongside this document and should be retrieved directly rather than guessed from memory:

- `references/phase_2g_model_comparison.csv` (`12` benchmark rows across `3` pairs and `4` models)
- `references/phase_2i_model_comparison.csv` (`12` benchmark rows across `3` pairs and `4` models)
- `references/phase_2k_model_comparison.csv` (`69` benchmark rows across `3` pairs and `23` candidate configurations)

### Phase 2G — Expanding Walk-Forward Benchmark (Level Forecasting)
- **Design:** Chronological expanding-window walk-forward validation (`989` validation folds per currency pair across `EUR/USD`, `USD/INR`, and `GBP/USD`).
- **Candidates:** `PersistenceForecaster`, `MeanForecaster`, `LinearRegressionForecaster`, `RidgeRegressionForecaster`.
- **Findings:**
  - `LinearRegressionForecaster` and `RidgeRegressionForecaster` trailed `PersistenceForecaster` by **`-1.45%` to `-4.38%` MAE** and **`-2.29%` to `-7.16%` RMSE** across all three pairs.
  - `MeanForecaster` severely degraded accuracy (`-835.62%` to `-2153.41%` MAE vs. Persistence) because stationary long-window sample means fail to track non-stationary exchange-rate levels.

### Phase 2I — Untouched Three-Way Chronological Split
- **Design:** Strict `70% / 15% / 15%` chronological split (`699` training / `150` validation / `150` untouched test observations per pair) to isolate validation selection bias from final test generalization.
- **Findings:**
  - **`EUR/USD`:** `PersistenceForecaster` remained selected (`Validation selected = True`) and strongest on the untouched test split (`Test MAE = 0.00269000`, `Test RMSE = 0.00355920`).
  - **`USD/INR`:** `RidgeRegressionForecaster` won validation (`+0.31%` MAE vs. Persistence), then fell behind on the untouched test split (**`-3.12%` MAE** and **`-2.19%` RMSE** relative to Persistence), demonstrating validation selection overfitting (the **winner's curse**).
  - **`GBP/USD`:** `RidgeRegressionForecaster` won validation (`+0.08%` MAE vs. Persistence) and posted `+0.96%` MAE improvement on test, while test RMSE change was negligible (`+0.0005%`).

### Phase 2K — Log-Return & Cross-Pair Benchmark
- **Design:** Reformulated targets as one-step log-returns `r_t = ln(P_t / P_{t-1})`, reconstructing point-level forecasts via `predicted_rate = last_observed_rate * exp(predicted_return)` so all MAE and RMSE metrics remained strictly comparable on exchange-rate levels.
- **Scope:** Evaluated `23` candidate configurations per pair (`69` benchmark rows across `EUR/USD`, `USD/INR`, and `GBP/USD`) spanning five CSV families: `baseline_return`, `baseline_level`, `control_level`, `ml_return_univariate`, and `ml_return_cross_pair`.
- **Pre-Committed Success Criteria:** A candidate had to achieve at least **`+2.0%` MAE improvement** and **`+0.5%` RMSE improvement** over Persistence on the untouched test set, with Diebold-Mariano / Clark-West (`DM/CW`) significance (`p < 0.05`).
- **Findings:** **`0 / 3` currency pairs** cleared the pre-committed practical and statistical thresholds on the untouched test set.

---

## 3. Causal Feature Engineering & Anti-Leakage Rules

When explaining the methodology behind Currency Intelligence regression baselines, emphasize five strict time-series hygiene rules verified in the research pipeline:

1. **No Shuffling:** Financial time series are evaluated strictly in ascending chronological order.
2. **Causal 7-Feature Vector (`lookback = 3`):** Each training and next-step feature vector is built exclusively from past observations using identical formulas and ddof conventions:
   - `lag_1`, `lag_2`, `lag_3` (the three preceding daily rates)
   - `rolling_mean_3` (mean over the prior 3 observations)
   - `rolling_std_3` (sample standard deviation with consistent ddof over the prior 3 observations)
   - `rate_change` (`lag_1 - lag_2`)
   - `rate_pct_change` (`(lag_1 - lag_2) / lag_2`)
3. **Training-Only Scaling:** Feature standardization parameters (means and standard deviations) are computed strictly within each training fold and applied to the subsequent target row, never fitted across future observations.
4. **Expanding Training Windows:** Every walk-forward forecast uses only historical data up to the forecast origin (`t`) to predict `t + 1`.
5. **Winner's Curse Disclosure:** Validation metrics used to pick a winning candidate are optimistically biased; unbiased evaluation requires an untouched chronological holdout test split.

---

## 4. Financial Data Interpretation & Operational Boundaries

Agents using this skill must enforce these communication standards:

- **ECB Reference Rates vs. Executable Quotes:** ECB euro foreign exchange reference rates are published once per ECB business day for informational reference. They do not represent live tradable interbank bid/ask spreads, retail wire pricing, or intraday market quotes.
- **Observed vs. Model-Generated Separation:** Clearly distinguish **observed** ECB conversion results or archived study observations from **model-generated** statistical expectations and benchmark metrics.
- **Unknown Future Dates (`target_date = null`):** Because ECB reference rates are not published on weekends or official ECB publication holidays (such as TARGET closing days), next-step model expectations carry no fabricated future calendar date (`target_date: null`).
- **Live Tool Coverage Boundary:** Only point-in-time conversion via `api:strale.io.x402.currency-convert` is enabled, with `EUR/USD` as the sole independently live-tested pair. Live historical FX analysis and multi-pair historical live analysis remain unavailable in this skill.
- **No Investment Advice:** Empirical model benchmarks and ECB reference conversions are informational only and must never be framed as trading signals or financial advice.
- **Bundled Data Inspection:** Always cite empirical numbers directly from `references/phase_2g_model_comparison.csv`, `references/phase_2i_model_comparison.csv`, and `references/phase_2k_model_comparison.csv` rather than extrapolating unverified metrics or inventing out-of-sample figures.
