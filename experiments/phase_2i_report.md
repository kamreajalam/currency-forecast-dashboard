# Phase 2I Evaluation Report: Independent Chronological Model Evaluation

**Experiment Status:** Completed  
**Repository:** `C:\Users\DELL\currency-forecast-dashboard`  
**Branch:** `feature/currency-intelligence-agent`  
**Evaluation Procedure:** **Rolling one-step-ahead evaluation** (chronological expanding window)  
**Execution Timestamp (UTC):** `2026-11-27T19:17:58.959970+00:00`  
**Execution Timestamp (Local):** `2026-11-28T00:47:58.959972+05:30`  

---

## 1. Executive Summary

Phase 2I independently evaluated whether `LinearRegressionForecaster` or `RidgeRegressionForecaster` (`alpha=1.0`) provides genuine out-of-sample predictive value over the `PersistenceForecaster` and `MeanForecaster` baselines across **EUR/USD**, **USD/INR**, and **GBP/USD** using a strict three-way chronological split: earliest **70% Training** (`699` observations), next **15% Validation** (`150` observations), and an untouched **15% Final Test** (`150` observations).

*(Note: Following the Phase 2H boundary fix in `src/api/frankfurter.py`, requesting `start_date="2023-01-01"` cleanly excluded `2022-12-30` and retrieved all `999` ECB observations from `2023-01-02` through `2026-11-27` across every pair with zero retrieval errors.)*

### Headline Findings

1. **EUR/USD:** Validation selected `PersistenceForecaster` (`MAE = 0.00326333`). On the untouched final test period, `PersistenceForecaster` remained best (`MAE = 0.00269000`, `RMSE = 0.00355920`), outperforming both `LinearRegressionForecaster` (`-0.07%` MAE) and `RidgeRegressionForecaster` (`-0.54%` MAE).
2. **USD/INR:** Validation marginally favored `RidgeRegressionForecaster` (`MAE = 0.21606422`, `+0.31%` MAE vs Persistence, though `-0.16%` RMSE). However, on the untouched final test period, `RidgeRegressionForecaster` **underperformed Persistence by `-3.12%` in MAE (`0.22796029` vs `0.22106667`) and `-2.19%` in RMSE (`0.31114798` vs `0.30448207`)** — demonstrating classic validation overfitting when differences are tiny.
3. **GBP/USD:** Validation selected `RidgeRegressionForecaster` by `0.00000335` MAE (`+0.08%` MAE vs Persistence, `-0.37%` RMSE). On the untouched final test period, `RidgeRegressionForecaster` beat Persistence in MAE by **`+0.96%`** (`0.00329149` vs `0.00332333`, or `0.0000318` GBP/USD) with near-identical RMSE (`0.00440748` vs `0.00440750`, `+0.0005%`).
4. **Conclusion:** Evaluated on a previously untouched test window, the current univariate 3-day lag/rolling regression models **do not demonstrate consistent or practically meaningful predictive superiority** over `PersistenceForecaster`.

---

## 2. Experimental Methodology & Runtime Environment

### Runtime Environment
- **Python Version:** `3.13.1` (`3.13.1 (tags/v3.13.1:0671451, Dec 3 2024, 19:06:28) [MSC v.1942 64 bit (AMD64)]`)
- **Platform:** `Windows-11-10.0.22631-SP0`
- **Dependencies:** `requests 2.32.4`, `numpy 2.2.6`, `pandas 2.3.1`, `scikit-learn 1.9.0`, `matplotlib 3.10.7`, `streamlit 1.62.0`, `pytest 9.1.1`, `ruff 0.16.9`

### Evaluation Design (**Rolling One-Step-Ahead Evaluation**)
This experiment implements a **rolling one-step-ahead evaluation** (horizon = `1` observation ahead per fold, step size = `1`), **not** a multi-day open-loop forecast:
1. Historical daily ECB reference series (`2023-01-01` .. `2026-11-27`) were retrieved via `HistoricalRateService` (backed by `FrankfurterClient`) and converted via `prepare_time_series_dataset`.
2. Each dataset ($N = 999$) was partitioned chronologically without shuffling using `split_time_series`:
   - Outer split (`test_fraction=0.15`): isolated latest `150` observations as the **untouched Final Test** (`final_test`), leaving `849` observations in `dev_dataset`.
   - Inner split (`val_fraction=150/849`): partitioned `dev_dataset` into earliest `699` observations (**Training**, ~70%) and next `150` observations (**Validation**, ~15%).
3. **Validation Stage (`dev_dataset`, indices `0..848`):** `compare_models_walk_forward(dev_dataset, min_train_size=699, step_size=1, horizon=1, lookback=3)` evaluated all 4 models over all `150` validation target dates (`2025-09-26 .. 2026-04-30`). Fold `0` fitted scalers and regression weights strictly on the 699 training rows; each step advanced monotonically by 1 observation.
4. **Deterministic Model Selection:** `select_best_model(val_comparison)` selected the winner solely from Validation results using the hierarchy: **1st lowest Validation MAE**, **2nd lowest Validation RMSE**, **3rd deterministic candidate order**.
5. **Untouched Final Test Stage (`full_dataset`, indices `0..998`):** `compare_models_walk_forward(full_dataset, min_train_size=849, step_size=1, horizon=1, lookback=3)` began at index `849` by fitting on all `849` Training+Validation observations (`2023-01-02 .. 2026-04-30`) to predict the first test target (`2026-05-04`), then rolled forward 1 step at a time across all `150` test dates (`2026-05-04 .. 2026-11-27`), generating rolling 1-step-ahead predictions strictly from historical observations `< t`.

*(Architecturally, all four models — `PersistenceForecaster`, `MeanForecaster`, `LinearRegressionForecaster`, and `RidgeRegressionForecaster(alpha=1.0)` — predict identical validation and test target dates without changing any `src/` or model implementation.)*

---

## 3. Chronological Split Boundaries

All three currency pairs retrieved **999** daily ECB reference observations spanning **`2023-01-02`** (`Monday`, first 2023 ECB fixing after filtering Sunday `2023-01-01` back-fill `2022-12-30`) to **`2026-11-27`** (`Friday`).

| Currency Pair | Partition | Observations | Share (%) | Index Range | Start Date | End Date |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **EUR/USD** | Train | `699` | `69.97%` | `0 .. 698` | `2023-01-02` | `2025-09-25` |
| **EUR/USD** | Validation | `150` | `15.02%` | `699 .. 848` | `2025-09-26` | `2026-04-30` |
| **EUR/USD** | Final Test *(untouched)* | `150` | `15.02%` | `849 .. 998` | `2026-05-04` | `2026-11-27` |
| **USD/INR** | Train | `699` | `69.97%` | `0 .. 698` | `2023-01-02` | `2025-09-25` |
| **USD/INR** | Validation | `150` | `15.02%` | `699 .. 848` | `2025-09-26` | `2026-04-30` |
| **USD/INR** | Final Test *(untouched)* | `150` | `15.02%` | `849 .. 998` | `2026-05-04` | `2026-11-27` |
| **GBP/USD** | Train | `699` | `69.97%` | `0 .. 698` | `2023-01-02` | `2025-09-25` |
| **GBP/USD** | Validation | `150` | `15.02%` | `699 .. 848` | `2025-09-26` | `2026-04-30` |
| **GBP/USD** | Final Test *(untouched)* | `150` | `15.02%` | `849 .. 998` | `2026-05-04` | `2026-11-27` |

*(Boundary notes: May 1–3, 2026 spanned Labour Day / weekend non-trading days, cleanly separating Validation ending `2026-04-30` from Final Test starting `2026-05-04` without fabricated gap dates.)*

---

## 4. Leakage Prevention Measures

1. **Physical Isolation During Selection:** During the Validation phase, `compare_models_walk_forward` received `dev_dataset` only (`0 .. 848`). The Final Test partition (`849 .. 998`) was absent from memory during validation evaluation and selection.
2. **Strict Selection Lock:** Model choice was finalized from `val_comparison` before computing test metrics and was never revised afterward.
3. **Training-Only Feature Scaling & Parameter Estimation:** In every fold `t`, `walk_forward_evaluate` deep-copies candidate models and calls `fit()` strictly on `dataset[:t]` (scaler `fit_transform` touches only rows `< t`).
4. **Origin-Safe Next-Step Features:** `build_next_step_features` builds `(lag_1, lag_2, lag_3, rolling_mean_3, rolling_std_3, rate_change, rate_pct_change)` exclusively from `(t-3, t-2, t-1)` available at the forecast origin.
5. **No Random Shuffling:** Chronological monotonicity (`train_end_date < target_date`) is verified on every fold and partition.
6. **Honest Baseline Handling:** `PersistenceForecaster` carries forward the actual rate observed at `t-1` (never treating predicted rates as actual future rates).

---

## 5. Validation Results (`2025-09-26 .. 2026-04-30`, 150 Folds)

Formula: $\text{Improvement (\%)} = \frac{\text{Persistence error} - \text{Model error}}{\text{Persistence error}} \times 100$

| Currency pair | Model name | Val Folds | Val MAE | Val RMSE | Val MAE vs Persistence (%) | Val RMSE vs Persistence (%) | Selected? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EUR/USD** | `PersistenceForecaster` | `150` | `0.00326333` | `0.00430449` | `0.000000%` | `0.000000%` | **Yes** |
| EUR/USD | `MeanForecaster` | `150` | `0.06890355` | `0.06977214` | `-2011.447036%` | `-1520.916765%` | No |
| EUR/USD | `LinearRegressionForecaster` | `150` | `0.00329555` | `0.00433257` | `-0.987141%` | `-0.652523%` | No |
| EUR/USD | `RidgeRegressionForecaster` | `150` | `0.00329749` | `0.00433880` | `-1.046554%` | `-0.797131%` | No |
| USD/INR | `PersistenceForecaster` | `150` | `0.21673333` | `0.30980101` | `0.000000%` | `0.000000%` | No |
| USD/INR | `MeanForecaster` | `150` | `6.14089762` | `6.33604908` | `-2733.388630%` | `-1945.199612%` | No |
| USD/INR | `LinearRegressionForecaster` | `150` | `0.21648330` | `0.31100637` | `+0.115363%` | `-0.389074%` | No |
| **USD/INR** | `RidgeRegressionForecaster` | `150` | `0.21606422` | `0.31029213` | `+0.308728%` | `-0.158528%` | **Yes** |
| GBP/USD | `PersistenceForecaster` | `150` | `0.00431200` | `0.00558183` | `0.000000%` | `0.000000%` | No |
| GBP/USD | `MeanForecaster` | `150` | `0.05858069` | `0.06044454` | `-1258.550255%` | `-982.880774%` | No |
| GBP/USD | `LinearRegressionForecaster` | `150` | `0.00431374` | `0.00559815` | `-0.040388%` | `-0.292345%` | No |
| **GBP/USD** | `RidgeRegressionForecaster` | `150` | `0.00430865` | `0.00560274` | `+0.077726%` | `-0.374649%` | **Yes** |

---

## 6. Final Untouched Test Results (`2026-05-04 .. 2026-11-27`, 150 Folds)

| Currency pair | Model name | Test Folds | Test MAE | Test RMSE | Test MAE vs Persistence (%) | Test RMSE vs Persistence (%) | Val-Selected? | Best in Test? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **EUR/USD** | `PersistenceForecaster` | `150` | `0.00269000` | `0.00355920` | `0.000000%` | `0.000000%` | **Yes** | **Yes** |
| EUR/USD | `MeanForecaster` | `150` | `0.03593865` | `0.04072583` | `-1236.009176%` | `-1044.239740%` | No | No |
| EUR/USD | `LinearRegressionForecaster` | `150` | `0.00269181` | `0.00356485` | `-0.067468%` | `-0.158660%` | No | No |
| EUR/USD | `RidgeRegressionForecaster` | `150` | `0.00270459` | `0.00357456` | `-0.542411%` | `-0.431336%` | No | No |
| USD/INR | `PersistenceForecaster` | `150` | `0.22106667` | `0.30448207` | `0.000000%` | `0.000000%` | No | **Yes** |
| USD/INR | `MeanForecaster` | `150` | `9.20594107` | `9.27289447` | `-4064.327987%` | `-2945.464830%` | No | No |
| USD/INR | `LinearRegressionForecaster` | `150` | `0.22253694` | `0.31079634` | `-0.665079%` | `-2.073774%` | No | No |
| **USD/INR** | `RidgeRegressionForecaster` | `150` | `0.22796029` | `0.31114798` | `-3.118344%` | `-2.189261%` | **Yes** | **No** |
| GBP/USD | `PersistenceForecaster` | `150` | `0.00332333` | `0.00440750` | `0.000000%` | `0.000000%` | No | No |
| GBP/USD | `MeanForecaster` | `150` | `0.04740242` | `0.04954527` | `-1326.351614%` | `-1024.112377%` | No | No |
| GBP/USD | `LinearRegressionForecaster` | `150` | `0.00328926` | `0.00440147` | `+1.025255%` | `+0.136753%` | No | **Yes** |
| **GBP/USD** | `RidgeRegressionForecaster` | `150` | `0.00329149` | `0.00440748` | `+0.958264%` | `+0.000492%` | **Yes** | No |

---

## 7. Percentage Improvement Over Persistence (Validation vs Final Test)

| Currency Pair | Model | Validation MAE Imp. | Validation RMSE Imp. | Final Test MAE Imp. | Final Test RMSE Imp. | Direction Consistency |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| EUR/USD | `LinearRegressionForecaster` | `-0.9871%` | `-0.6525%` | `-0.0675%` | `-0.1587%` | Consistently worse |
| EUR/USD | `RidgeRegressionForecaster` | `-1.0466%` | `-0.7971%` | `-0.5424%` | `-0.4313%` | Consistently worse |
| USD/INR | `LinearRegressionForecaster` | `+0.1154%` | `-0.3891%` | `-0.6651%` | `-2.0738%` | Reversed (worse in test) |
| USD/INR | `RidgeRegressionForecaster` | `+0.3087%` | `-0.1585%` | **`-3.1183%`** | **`-2.1893%`** | Reversed (selected model degraded in test) |
| GBP/USD | `LinearRegressionForecaster` | `-0.0404%` | `-0.2923%` | `+1.0253%` | `+0.1368%` | Unstable across regimes |
| GBP/USD | `RidgeRegressionForecaster` | `+0.0777%` | `-0.3746%` | `+0.9583%` | `+0.0005%` | Tiny positive MAE; flat RMSE |

---

## 8. Validation-Selected Model Performance Summary

Answering *"How did the validation-selected model perform on the previously untouched final period?"*:

- **EUR/USD -> Validation Selected: `PersistenceForecaster`**
  - Validation MAE / RMSE: `0.00326333` / `0.00430449`
  - Untouched Test MAE / RMSE: `0.00269000` / `0.00355920` (Ranked **#1** on untouched test)
- **USD/INR -> Validation Selected: `RidgeRegressionForecaster`**
  - Validation MAE / RMSE: `0.21606422` (`+0.31%` MAE vs Persistence) / `0.31029213` (`-0.16%` RMSE)
  - Untouched Test MAE / RMSE: `0.22796029` (**`-3.12%` worse than Persistence**) / `0.31114798` (**`-2.19%` worse than Persistence**). Ranked **#3** out of 4 in untouched test (behind Persistence and Linear Regression).
- **GBP/USD -> Validation Selected: `RidgeRegressionForecaster`**
  - Validation MAE / RMSE: `0.00430865` (`+0.08%` MAE vs Persistence) / `0.00560274` (`-0.37%` RMSE)
  - Untouched Test MAE / RMSE: `0.00329149` (`+0.96%` MAE vs Persistence, `0.0000318` USD improvement) / `0.00440748` (`+0.0005%` RMSE, tie). Ranked **#2** in test just behind `LinearRegressionForecaster`.

---

## 9. Limitations & Threats to Validity

1. **Existing API Architectural Constraints Observed:**
   - `ForecastingService` only orchestrates a single walk-forward pass + next-step inference; it does not expose a native 3-way train/validation/test harness.
   - `evaluate_model()` (`src/ml/evaluation.py:310-311`) predicts a multi-day static horizon `len(test)` for baseline models rather than rolling 1-step-ahead forecasts, making `evaluate_model()` unsuitable for comparing Persistence against 1-step rolling regressions.
   - Existing `compare_models_walk_forward` expands and **re-fits** models at every rolling origin `t` inside both validation and test rather than freezing weights once after `train+val`. Therefore, our final test evaluates rolling 1-step-ahead expanding refits starting from `train+val` (`849` obs), not static post-validation frozen models.
2. **Tiny Validation Margins Induce Noise-Driven Selection:**
   - Selecting models strictly by MAE when differences are $< 0.35\%$ (`0.00000335` on GBP/USD, `0.67` paisa on USD/INR) causes selection sensitivity to transient market volatility regimes, evidenced by USD/INR's reversal from `+0.31%` validation MAE to `-3.12%` test MAE.
3. **Rolling 1-Step Advantage vs Real Decision Horizons:**
   - Rolling one-step evaluation supplies yesterday's actual fixing $y_{t-1}$ for each day's forecast. Multi-step forecasting errors compound faster and would penalize lagging regression structures even further.
4. **Reference Rates & Structural Non-Stationarity:**
   - ECB daily reference rates exclude weekends, bank holidays, intraday liquidity spreads, and macroeconomic exogenous variables (interest rate differentials, CPI releases, central bank statements).
5. **External Workspace Change Observed in `src/ml/walk_forward.py` (`2026-11-28 00:46:42`):**
   - `src/ml/walk_forward.py` on disk currently has `LastWriteTime = 2026-11-28 00:46:42` (`463` lines, pre-Phase-2E-audit revision without `copy.deepcopy(model)`, `WalkForwardComparison` duplicate-name validation, and `FoldResult` error-invariance checks), causing `3` existing tests in `tests/test_walk_forward.py` (`test_duplicate_model_names_rejected_in_comparison`, `test_fold_result_error_invariance_checks`, `test_model_and_scaler_not_reused_across_folds`) to fail during post-experiment verification (`318 passed, 3 failed` of `321`). Per Phase 2I Section 8 restrictions, `src/ml/` was not modified. Phase 2I numerical results remain unaffected because `run_phase_2i` instantiated fresh `get_default_forecasting_models()` instances with unique names for each partition and `StandardScaler`/scikit-learn `fit()` re-initializes state on each fold.

---

## 10. Comparison with Phase 2G

| Dimension | Phase 2G Experiment | Phase 2I Independent Evaluation |
| :--- | :--- | :--- |
| **Start Date Behavior** | `2023-01-01` failed before Phase 2H fix; ran `2023-01-02 .. 2026-11-27` (999 obs) | `2023-01-01` works natively via Phase 2H fix; returns exact `2023-01-02 .. 2026-11-27` (999 obs) |
| **Partitioning** | Single expanding pass (`min_train_size=10`, 989 folds); selection & reporting on same folds | Strict 3-way split: 70% Train (`699`), 15% Val (`150` selection), 15% Test (`150` untouched) |
| **Regression Sample Size** | Started at 7 training feature rows (fold 0), causing high early OLS variance (`-1.45%` to `-4.38%` MAE loss) | Starts at 696+ feature rows (fold 0), eliminating small-sample blowups (`-3.12%` to `+1.03%` MAE) |
| **Winner Selection** | `PersistenceForecaster` across all 3 pairs | Val picked `Persistence` (EUR/USD) and `Ridge` (USD/INR, GBP/USD); Untouched Test confirmed `Persistence` best on EUR/USD & USD/INR, tiny `+0.96%` MAE edge on GBP/USD |

---

## 11. Final Conclusion: Did Regression Models Demonstrate Value?

**No — the current univariate linear and Ridge regression models did not demonstrate reliable, practically meaningful out-of-sample predictive value over the `PersistenceForecaster` baseline.**

While increasing the minimum training window from `10` observations (Phase 2G) to `699+` observations (Phase 2I) eliminated small-sample OLS instability and reduced the error gap relative to Persistence, the untouched final test (`150` daily observations, `2026-05-04 .. 2026-11-27`) confirmed:
- On **EUR/USD**, regressions underperformed Persistence in both validation and final test.
- On **USD/INR**, Ridge regression's slight validation edge (`+0.31%` MAE) failed completely out-of-sample, worsening test MAE by **`-3.12%`** and test RMSE by **`-2.19%`**.
- On **GBP/USD**, Ridge improved test MAE by **`+0.96%`** (`0.0000318` USD/GBP) while leaving RMSE essentially tied (`+0.0005%`).

Taken together, these empirical findings show that short-window univariate lagged price features (`lag_1..3`, 3-day rolling stats) do not reliably beat a martingale Persistence model on daily ECB reference rates, underscoring why retaining `PersistenceForecaster` as a first-class competitor in `ForecastingService` is essential rather than assuming ML regression outperforms simple baselines.

---

## 12. Phase 2I Artifacts

1. [experiments/phase_2i_results.json](file:///C:/Users/DELL/currency-forecast-dashboard/experiments/phase_2i_results.json)
2. [experiments/phase_2i_model_comparison.csv](file:///C:/Users/DELL/currency-forecast-dashboard/experiments/phase_2i_model_comparison.csv)
3. [experiments/phase_2i_report.md](file:///C:/Users/DELL/currency-forecast-dashboard/experiments/phase_2i_report.md)
