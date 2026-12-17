# Phase 2J Experiment Proposal: Comparative Return-Space & Cross-Pair Evaluation (Proposed Phase 2K)

**Project:** Currency Intelligence Agent  
**Repository:** `C:\Users\DELL\currency-forecast-dashboard`  
**Branch:** `feature/currency-intelligence-agent`  
**Date:** `2026-11-28`  
**Status:** Research Proposal Only (Not Yet Executed; No Code Modified)

---

## 1. Hypothesis

### Primary Hypothesis ($H_1$)
Reformulating the regression target from **raw non-stationary price levels ($y_t$)** to **stationary daily log-returns ($r_t = \ln(y_t / y_{t-1})$)** anchored around the previous day's fixing ($\hat{y}_t = y_{t-1}\exp(\hat{r}_t)$), combined with causal return/volatility features and lagged Frankfurter G10 cross-pair context, reduces parameter overfitting and eliminates level extrapolation errors relative to the current raw-level `LinearRegressionForecaster` and `RidgeRegressionForecaster` models, enabling out-of-sample improvement over `PersistenceForecaster` on at least one currency pair when evaluated on an untouched test period.

### Secondary Hypotheses
- **$H_2$ (Adaptive Statistical Baselines):** Short-window smoothing baselines (`RollingMean(W=5, 20)`, `RollingMedian(W=5, 20)`) and regularized trend models (`ShrinkageDrift(W=20, lambda=0.25)`) outperform `MeanForecaster` (`-835%` to `-4064%` error in Phase 2G/2I) across all pairs, while `PersistenceForecaster` remains competitive or superior against smoothing on martingale FX series.
- **$H_3$ (Cross-Pair Spillover):** Adding strictly lagged (`t-1`) log-returns of major Frankfurter ECB cross pairs (e.g., `EUR/USD`, `GBP/USD`, `USD/JPY`, `EUR/CHF`) improves 1-step-ahead forecasting on `USD/INR` or `GBP/USD` relative to univariate single-pair return features alone.
- **Null Hypothesis ($H_0$):** Under efficient daily reference-rate pricing (Meese & Rogoff, 1983; Rossi, 2013), neither return-space regressions nor cross-pair ECB basket models achieve consistent, statistically and practically meaningful out-of-sample MAE/RMSE gains ($\ge 2.0\%$ MAE with $\ge 0.0\%$ RMSE improvement) over `PersistenceForecaster` on the untouched final test partition.

---

## 2. Dataset Requirements

1. **Data Provider:** Existing `FrankfurterClient` and `HistoricalRateService` (daily ECB reference exchange rates published ~16:00 CET on ECB bank business days — **not** intraday executable quotes).
2. **Primary Target Pairs:**
   - `EUR/USD`
   - `USD/INR`
   - `GBP/USD`
3. **Auxiliary Cross-Pair Series (Frankfurter Same-Calendar Context):**
   - `USD/JPY`, `EUR/CHF`, `EUR/GBP`, `USD/CAD`, `USD/AUD` retrieved over the identical date range and inner-joined strictly on **exact observed common ECB dates** (`dates_target == dates_context`), preserving all weekend/holiday gaps without forward-filling missing days or fabricating dates.
4. **Historical Horizon & Minimum Sample Constraints:**
   - Primary comparability window: **`2023-01-01` .. latest UTC date** (utilizing Phase 2H boundary hardening; yields `>= 999` observations starting `2023-01-02`).
   - Optional secondary extended check: `2018-01-01 .. latest` to test regime robustness across multiple monetary cycles (kept explicitly separate from `2023+` tables).
   - Warmup requirement: Longest rolling feature window $W = 20$ plus `1` day return lag requires `min_feature_warmup = 21` observations. Therefore, **identical target dates** across ALL models (including baselines) require aligning evaluation start indices at $t \ge \text{train\_end} + 1$ with `train_size >= 100` (specifically `train_size = round(N * 0.70) - 21` regression samples $\approx 678$ rows, so zero warmup target dates differ across baselines and feature models!).

---

## 3. Baselines

All candidate models must be compared over the **exact same validation and test target dates** against the following statistical baselines (implemented strictly causally using observations `<= t-1`):

1. **`PersistenceForecaster` *(Mandatory Reference Baseline)*:** $\hat{y}_t = y_{t-1}$.
2. **`MeanForecaster` *(Existing Continuity Baseline)*:** $\hat{y}_t = \frac{1}{t}\sum_{i=0}^{t-1} y_i$.
3. **`RollingMean(W=5)` and `RollingMean(W=20)`:** $\hat{y}_t = \frac{1}{W}\sum_{i=1}^{W} y_{t-i}$.
4. **`RollingMedian(W=5)` and `RollingMedian(W=20)`:** $\hat{y}_t = \text{median}(y_{t-W}, \dots, y_{t-1})$.
5. **`SimpleDrift`:** $\hat{y}_t = y_{t-1} + \frac{y_{t-1} - y_0}{t - 1}$.
6. **`ShrinkageDrift(W=20, lambda=0.25)`:** $\hat{y}_t = y_{t-1} + 0.25 \cdot \frac{y_{t-1} - y_{t-1-W}}{W}$.

---

## 4. Candidate Features

All candidate features are strictly causal (computed solely from observations $\le t-1$ available at forecast origin `t-1`), fitted via `StandardScaler` on training feature rows only, never using future `target_date` metadata:

### Group A: Univariate Stationary Return & Risk Features (predicting target $r_t = \ln(y_t / y_{t-1})$)
1. **Lagged 1-day Log-Returns:** $r_{t-1}, r_{t-2}, r_{t-3}$ where $r_k = \ln(y_k / y_{k-1})$.
2. **Multi-Day Cumulative Returns (Momentum):** $r_{t-1}^{(5)} = \ln(y_{t-1} / y_{t-6})$ and $r_{t-1}^{(20)} = \ln(y_{t-1} / y_{t-21})$.
3. **Scale-Free Rolling SMA Spread Ratios:** $z_{t-1}^{(5)} = \ln(y_{t-1} / \text{SMA}_5(y_{t-1}))$ and $z_{t-1}^{(20)} = \ln(y_{t-1} / \text{SMA}_{20}(y_{t-1}))$.
4. **EWMA Log-Return:** $\text{ewm}_{t-1}^{(5)}$ ($\alpha = 2/6$) and $\text{ewm}_{t-1}^{(20)}$ ($\alpha = 2/21$) computed causally from $0 .. t-1$.
5. **Volatility-Adjusted Momentum & Regime Ratio:** $m_{t-1}^{(20)} = \frac{r_{t-1}^{(20)}}{\sigma_{t-1}^{(20)}\sqrt{20} + \epsilon}$ and realized volatility ratio $\frac{\sigma_{t-1}^{(5)} + \epsilon}{\sigma_{t-1}^{(20)} + \epsilon}$ (with $\epsilon = 10^{-8}$).

### Group B: Causal Cross-Pair ECB Context Features *(Frankfurter Only)*
Computed strictly at $\le t-1$ after aligning shared ECB trading dates:
1. **Equal-Weighted Lagged G10 USD Proxy Return ($t-1$):** Mean of $\ln(c_{t-1}/c_{t-2})$ across major USD pairs (`EUR/USD`, `GBP/USD`, inverted `USD/JPY`, `USD/CAD`, `USD/AUD`) excluding the target pair itself.
2. **Pair-Specific Lagged Anchor Returns ($t-1$):**
   - For `EUR/USD`: lagged `GBP/USD`, `USD/JPY` returns ($r_{t-1}$).
   - For `USD/INR`: lagged `EUR/USD`, `USD/JPY`, `GBP/USD` returns ($r_{t-1}$).
   - For `GBP/USD`: lagged `EUR/USD`, `EUR/GBP` returns ($r_{t-1}$).

---

## 5. Models

Evaluate strictly in rolling 1-step-ahead chronological walk-forward comparison:
1. **Statistical Baselines:** Section 3 (`PersistenceForecaster` as mandatory reference + existing `MeanForecaster` + `RollingMean`, `RollingMedian`, `SimpleDrift`, `ShrinkageDrift`).
2. **Current Phase 2D/2I Level Models *(Control Benchmark)*:**
   - `LinearRegressionForecaster` (raw level, existing 7 features)
   - `RidgeRegressionForecaster(alpha=1.0)` (raw level, existing 7 features)
3. **Return-Space Univariate Linear Models *(Group A Features)*:**
   - `ReturnLinearRegression` (OLS on Group A predicting $\hat{r}_t$)
   - `ReturnRidge` ($\alpha \in \{1.0, 10.0, 100.0\}$, selected strictly inside Validation — stronger regularization to suppress daily FX noise)
   - `ReturnElasticNet` ($\alpha \in \{0.001, 0.01\}$, $l_1\text{-ratio}=0.5$, selected strictly inside Validation for sparse feature selection)
4. **Return-Space Cross-Pair Models *(Group A + Group B Features)*:**
   - `CrossPairReturnRidge` ($\alpha \in \{1.0, 10.0, 100.0\}$, selected strictly inside Validation)

*(All ML models use scikit-learn `StandardScaler` fit strictly inside the active training window, reconstructing $\hat{y}_t = y_{t-1}\exp(\hat{r}_t)$.)*

---

## 6. Validation Strategy

1. **Chronological Three-Way Split:**
   - **Training (`earliest 70%`):** Used to fit fold-0 weights and start cumulative training windows.
   - **Validation (`next 15%`):** Evaluated using rolling 1-step-ahead expanding windows (`min_train_size = n_train`). Used **exclusively** to select hyperparameters ($\alpha$) and the single candidate model per pair.
   - **Untouched Final Test (`latest 15%`):** Strictly isolated from all hyperparameter tuning and model selection decisions. Evaluated once via rolling 1-step-ahead expanding evaluation (`min_train_size = n_train + n_val`) starting from the Validation-selected model's full `train + val` refit.
2. **Identical Target Dates Guarantee:** Enforce exact equality `val_comparison.target_dates == val.dates` and `test_comparison.target_dates == test.dates` across every single baseline and ML model (warmup windows are absorbed cleanly inside the `train` partition, never shifting `val` or `test` dates!).
3. **Deterministic Selection Rule (Validation Only):**
   - **Primary Metric:** Lowest Validation MAE.
   - **Secondary Metric (Tie-Breaker):** Lowest Validation RMSE.
   - **Tertiary Tie-Breaker:** Parsimony / complexity order (prefer simpler `PersistenceForecaster` -> `Statistical Baselines` -> `Univariate Return` -> `Cross-Pair Return` if errors match to machine precision).
4. **Distinguishing Signal vs. Artifacts:**
   - **Overfitting vs. Genuine Signal:** Detected directly by comparing `(Validation MAE/RMSE Improvement vs Persistence)` against `(Untouched Test MAE/RMSE Improvement vs Persistence)`. A positive Validation edge that flips negative in Test (like Phase 2I `USD/INR`: `+0.31% -> -3.12%`) confirms overfitting.
   - **Small Numerical Fluctuations vs. Material Gain:** Measured via practical percentage materiality thresholds + statistical significance (`Clark-West` / `Diebold-Mariano`) rather than accepting raw $< 1\%$ noisy differences.
   - **Regime-Dependent Performance:** Tracked by inspecting cumulative error over quarterly sub-periods / high-vs-low rolling volatility terciles within Validation and reporting stability (without re-selecting on Test!).

---

## 7. Evaluation Metrics

For every currency pair (`EUR/USD`, `USD/INR`, `GBP/USD`) on **both** Validation and Untouched Final Test separately:
1. **Primary Metrics:**
   - Mean Absolute Error (**MAE**)
   - Root Mean Squared Error (**RMSE**)
2. **Relative Baseline Comparisons:**
   - $\text{MAE Improvement (\%)} = \frac{\text{Persistence MAE} - \text{Model MAE}}{\text{Persistence MAE}} \times 100$
   - $\text{RMSE Improvement (\%)} = \frac{\text{Persistence RMSE} - \text{Model RMSE}}{\text{Persistence RMSE}} \times 100$
   *(Guarded cleanly as `"unavailable"` if `Persistence error == 0`.)*
3. **Diagnostic Statistical & Directional Checks *(Descriptive Only — Not for Retuning on Test)*:**
   - One-sided **Clark & West (2007)** MSPE-adjusted $t$-statistic & $p$-value (for nested linear/Ridge models vs driftless random walk Persistence), plus **Diebold-Mariano (1995)** statistic (for non-nested comparisons).
   - Directional sign accuracy (% of days where $\text{sign}(\hat{y}_t - y_{t-1}) == \text{sign}(y_t - y_{t-1})$ when $\hat{y}_t \neq y_{t-1}$).
   - High-volatility vs. low-volatility regime breakdown inside Validation.

---

## 8. Success Criteria (Quantitative & Meaningful)

A candidate model family is judged to provide **genuine, practically meaningful predictive value** over `PersistenceForecaster` **only if ALL of the following hold on the Untouched Final Test period**:

1. **Outperforms `PersistenceForecaster` on Both Metrics:**
   - **MAE improvement $\ge +2.0\%$** relative to Persistence, **AND**
   - **RMSE improvement $\ge +0.5\%$** (must never improve MAE slightly while worsening RMSE).
2. **Cross-Pair Consistency:**
   - Achieves meaningful gains on **at least 2 out of 3 currency pairs** (not an isolated sub-pip fluctuation on one pair).
3. **Statistical Validation:**
   - Validation-selected winner also beats `PersistenceForecaster` in the untouched Final Test with **Clark-West / Diebold-Mariano $p < 0.05$** (guarding against random-walk sampling variance).
4. **Zero Lookahead Audit Pass:**
   - Verified with spy/deepcopy isolation and causal date assertions matching existing `src/ml/walk_forward.py` standards.

---

## 9. Failure Criteria (Honest Null Acceptance Rules)

If ANY of the following occur during the experiment, reject promotion of the candidate models and **keep `PersistenceForecaster` as the primary production model**:

1. Validation-selected regression models show **negative improvement** in the untouched Final Test (e.g., repeating Phase 2I `USD/INR` `-3.12%` degradation) or outperform on MAE while degrading RMSE.
2. Best improvements across pairs fall within **sub-1% numerical noise (`< +2.0%` MAE)** or fail Clark-West/Diebold-Mariano significance ($p \ge 0.05$).
3. Improvement appears only in Validation and vanishes across volatility regimes or in the untouched Final Test.

*(Under null outcome, document findings honestly: daily ECB reference rates follow near-martingale dynamics, so the production system will retain `PersistenceForecaster` cleanly without adding unnecessary complexity.)*

---

## 10. Expected Artifacts

If Phase 2K is authorized and executed in a future phase, it must generate the following reproducible artifacts matching Phase 2G/2I audit standards:
1. `experiments/phase_2k_results.json` — Raw per-fold predictions/summaries, exact partition index/date boundaries, environment/dependency versions, Validation and Test metrics, Clark-West / Diebold-Mariano statistics, and leakage-check assertions.
2. `experiments/phase_2k_model_comparison.csv` — Complete side-by-side table across all baselines, return-space regressions, cross-pair models, and pairs with MAE, RMSE, fold counts, and `% improvement vs Persistence` for both Validation and Untouched Final Test.
3. `experiments/phase_2k_report.md` — Comprehensive analysis answering each hypothesis honestly against the pre-committed success and failure criteria, without exaggerating minor differences.
