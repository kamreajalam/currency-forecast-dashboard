# Phase 2K Report: Return-Based Forecasting Experiment

**Project:** Currency Intelligence Agent  
**Repository:** `C:\Users\DELL\currency-forecast-dashboard`  
**Branch:** `feature/currency-intelligence-agent`  
**Experiment Type:** Controlled offline evaluation (zero production integration; `src/`, `tests/`, `app.py`, and prior artifacts unmodified)  
**Artifact Ledger:**
- Machine-readable results: `experiments/phase_2k_results.json`
- Full model matrix CSV: `experiments/phase_2k_model_comparison.csv`
- Narrative & audit report: `experiments/phase_2k_report.md`

---

## 1. Executive Summary

Phase 2K tested the Phase 2J proposal hypotheses across **EUR/USD**, **USD/INR**, and **GBP/USD** using 999 daily ECB reference-rate observations (`2023-01-02` to `2026-11-27`) partitioned chronologically (`70%` train / `15%` validation / `15%` untouched final test, with `warmup = 21` observations and zero forward-filling across calendar gaps). Across **23 frozen candidate configurations** — covering zero-return Persistence, return-space rolling/drift/shrinkage baselines, level-smoothing baselines, unmodified Phase 2G/2I level-regression continuity controls, Group A univariate log-return regressions, and Group B G10 cross-pair log-return Ridge regressions — **the null hypothesis ($H_0$) is retained: zero-return Persistence remains undefeated under the pre-committed Phase 2J criteria.**

Specifically, on the **untouched final 15% test period** (`2026-05-04` to `2026-11-27`, `n = 150` observations per pair):

- **Validation selection -> Untouched Test performance:**
  - **EUR/USD:** Validation selected **`ZeroReturnPersistence`** (`MAE = 0.00326333`, `RMSE = 0.00430449`). Every non-trivial candidate worsened Validation error. In Final Test, `ZeroReturnPersistence` achieved `MAE = 0.00269000`, `RMSE = 0.00355920` (`+0.0000%` relative gain). Unvalidated `ShrinkageDriftReturn(W=20, lam=0.25)` edged Persistence on test by only `+0.0282%` MAE (`0.00268924`) and `+0.3127%` RMSE (`0.00354808`), with non-significant Clark–West (`p = 0.1208`) and Diebold–Mariano (`p = 0.4718`) tests.
  - **USD/INR:** Validation selected **`ReturnElasticNet(alpha=0.001, l1=0.5)`** (`+0.8022%` Val MAE improvement, `+0.4443%` Val RMSE improvement). In Final Test, it **failed to generalize**, underperforming Persistence by **`-0.6602%` MAE** (`0.22252620` vs `0.22106667`) and **`-0.3927%` RMSE** (`0.30567779` vs `0.30448207`). Notably, both `ReturnElasticNet` alphas (`0.001` and `0.01`) produced bitwise-identical metrics on all pairs because L1 soft-thresholding thresholds (`0.0005` and `0.005`) appear to exceed standardized daily FX return cross-covariances (daily return std `~0.0023–0.0042`), yielding intercept-only expanding return drift that benefited from 2023–2025 INR depreciation during validation before reversing in final test.
  - **GBP/USD:** Validation selected the continuity control **`RidgeRegressionForecaster(Level, alpha=1.0)`** (`+0.0777%` Val MAE improvement, `-0.3746%` Val RMSE improvement) because **every** return-space baseline and ML candidate lost to Persistence on GBP/USD Validation. In Final Test, `RidgeRegressionForecaster(Level, alpha=1.0)` achieved **`+0.9583%` MAE improvement** (`0.00329149` vs `0.00332333`) and **`+0.0005%` RMSE improvement** (`0.00440748` vs `0.00440750`, DM `p = 0.9995`), matching Phase 2I identically. Among return-space models, `CrossPairReturnRidge(alpha=100.0)` achieved `+0.5254%` MAE and `+0.1272%` RMSE in Final Test (`p_CW = 0.1897`), after losing `-1.5923%` MAE and `-1.1271%` RMSE on Validation.
- **Pre-Committed Threshold Verdict (`>= +2.0%` MAE AND `>= +0.5%` RMSE on `>= 2/3` pairs with `p < 0.05`):** **`0/3` pairs passed** for validation-selected models — and **`0/3` pairs passed across any of the 23 evaluated candidates**, even ignoring validation selection or statistical significance.

**Overall Conclusion:** Transforming non-stationary FX rates to daily log returns eliminates catastrophic level-lag failures (`MeanForecaster` degraded error by `-1024%` to `-4064%`), confirming the structural soundness of return modeling ($H_2$ partially confirmed), **but daily Frankfurter ECB fixing returns do not contain exploitable linear univariate or G10 cross-pair autoregressive predictability sufficient to replace `PersistenceForecaster` in production.**

---

## 2. Research Hypotheses

Consistent with `experiments/phase_2j_experiment_proposal.md` (zero conflicts with user prompt specifications), Phase 2K tested four pre-registered hypotheses:

1. **Primary Hypothesis ($H_1$ — Return Space & Cross-Pair ML Superiority):** Reformulating the regression target from raw levels ($P_t$) to stationary daily log returns ($r_t = \ln(P_t / P_{t-1})$) anchored to $P_{t-1}$ via $\hat{P}_t = P_{t-1}\exp(\hat{r}_t)$, using causal Group A return/volatility/momentum features and Group B lagged G10 Frankfurter cross-pair features, reduces parameter overfitting compared to level-space regressions and yields practically meaningful out-of-sample improvement over Persistence (`>= +2.0%` MAE and `>= +0.5%` RMSE on `>= 2/3` pairs on untouched test).
2. **Secondary Hypothesis ($H_2$ — Adaptive Statistical Baselines vs Global Level Mean):** Short-window return/level smoothers (`RollingMean`, `RollingMedian`) and regularized return drift baselines (`ShrinkageDriftReturn`) dramatically outperform expanding global `MeanForecaster(Level)` across all pairs, while `ZeroReturnPersistence` remains competitive or superior against smoothing on near-martingale FX returns.
3. **Secondary Hypothesis ($H_3$ — Cross-Pair ECB Spillover):** Adding strictly lagged ($t-1$) G10 cross-pair log returns (`USD/JPY`, `EUR/USD`, `GBP/USD`, `EUR/GBP`, plus an equal-weighted USD G10 basket proxy) improves 1-step-ahead forecasting on `USD/INR`, `EUR/USD`, or `GBP/USD` relative to univariate Group A features alone.
4. **Null Hypothesis ($H_0$ — Efficient Daily Reference-Rate Martingale):** Under near-efficient daily reference-rate pricing (Meese & Rogoff, 1983; Rossi, 2013), neither stationary return regressions nor Frankfurter G10 cross-pair Ridge models achieve consistent, practically significant (`>= +2.0%` MAE and `>= +0.5%` RMSE across `>= 2/3` pairs) and statistically significant (`p < 0.05`) gains over `ZeroReturnPersistence` on the untouched final test partition.

---

## 3. Dataset Description

All series were fetched live via `src.api.frankfurter.FrankfurterClient` and `src.core.history.HistoricalRateService` (with Phase 2H weekend/holiday boundary filtering active) at execution timestamp **`2026-11-27T19:43:48.571950+00:00`** (`2026-11-28T01:13:48.571953+05:30` local).

- **Target Pairs (`3`):** `EUR/USD`, `USD/INR`, `GBP/USD`
- **Auxiliary Cross Pairs (`5`):** `USD/JPY`, `EUR/CHF`, `EUR/GBP`, `USD/CAD`, `USD/AUD`
- **Requested Interval:** `2023-01-01` to `2026-11-27` (`exec_utc.date()`)
- **Actual Observed Interval:** `2023-01-02` to `2026-11-27` (Sunday `2023-01-01` had no ECB publication; Phase 2H correctly excluded any prior `2022-12-30` fixing).
- **Calendar Alignment:** All **8** target and auxiliary pairs returned **identical exact ECB trading-day calendars (`999` observations each)**, requiring zero forward-filling, interpolation, or synthetic fabrication.

| Currency Pair | Obs Count | First Obs (`2023-01-02`) | Last Obs (`2026-11-27`) | Calendar Span (Days) | Missing Calendar Days | Missing Weekends | Missing ECB Weekday Holidays |
|---|---:|---:|---:|---:|---:|---:|---:|
| `EUR/USD` | 999 | 1.0683 | 1.0957 | 1,426 | 427 | 406 | 21 |
| `USD/INR` | 999 | 82.7800 | 93.0000 | 1,426 | 427 | 406 | 21 |
| `GBP/USD` | 999 | 1.2053 | 1.3122 | 1,426 | 427 | 406 | 21 |

Sample of the 21 missing weekday ECB holidays (observed identically across all 8 pairs): `2023-04-07`, `2023-04-10`, `2023-05-01`, `2023-12-25`, `2023-12-26`, `2024-01-01`, `2024-03-29`, `2024-04-01`, `2024-05-01`, `2024-12-25`, `2024-12-26`, `2025-01-01`.

---

## 4. Return Transformation

For observed positive spot reference rates $P_t > 0$ at trading index $t \in \{1, \dots, N-1\}$:

1. **Forward Log-Return Transformation:**
   $$r_t = \ln\!\left(\frac{P_t}{P_{t-1}}\right)$$
2. **Exact Level Reconstruction from Predicted Return $\hat{r}_t$:**
   $$\hat{P}_t = P_{t-1} \exp(\hat{r}_t)$$
3. **Implied Log Return for Level-Space Controls:**  
   For legacy level-space candidates outputting $\hat{P}_t$, the implied predicted return is evaluated identically via $\hat{r}_t = \ln(\hat{P}_t / P_{t-1})$.
4. **Error & Improvement Definitions:**  
   Both level errors ($P_t - \hat{P}_t$) and log-return errors ($r_t - \hat{r}_t$) are computed identically over the same target dates. Relative improvement over zero-return Persistence (`predicted_return = 0`, `predicted_rate = P_{t-1}`) is defined separately for MAE and RMSE as:
   $$\text{Improvement}(\%) = \frac{\text{Error}_{\text{Persistence}} - \text{Error}_{\text{Candidate}}}{\text{Error}_{\text{Persistence}}} \times 100$$

Positive values indicate lower error than Persistence; negative values indicate degradation relative to Persistence.

---

## 5. Candidate Definitions and Formulas

All 23 frozen candidates (`max_iter=5000` for ElasticNet, deterministic closed-form / SVD / Cholesky solvers otherwise) operate strictly on observed history $\{P_0, \dots, P_{t-1}\}$ when forecasting step $t$:

### 5.1 Return-Space Statistical Baselines (`baseline_return`)

1. **`ZeroReturnPersistence`:** $\hat{r}_t = 0$, giving $\hat{P}_t = P_{t-1}$. (Canonical zero-drift random-walk benchmark.)
2. **`RollingMeanReturn(W=5)`:** $\hat{r}_t = \frac{1}{5}\sum_{i=t-5}^{t-1} r_i$.
3. **`RollingMeanReturn(W=20)`:** $\hat{r}_t = \frac{1}{20}\sum_{i=t-20}^{t-1} r_i$.
4. **`RollingMedianReturn(W=5)`:** $\hat{r}_t = \operatorname{median}(r_{t-5}, \dots, r_{t-1})$.
5. **`RollingMedianReturn(W=20)`:** $\hat{r}_t = \operatorname{median}(r_{t-20}, \dots, r_{t-1})$.
6. **`SimpleDriftReturn`:** Full expanding sample mean of prior log returns:
   $$\hat{r}_t = \frac{1}{t-1}\sum_{i=1}^{t-1} r_i = \frac{\ln(P_{t-1} / P_0)}{t-1}$$
7. **`ShrinkageDriftReturn(W=20, lam=0.25)`:** Shrinks trailing 20-day mean return toward zero-return Persistence ($\lambda \bar{r}_{20} + (1-\lambda)\cdot 0$):
   $$\hat{r}_t = \lambda \cdot \frac{1}{20}\sum_{i=t-20}^{t-1} r_i = 0.25 \cdot \frac{\ln(P_{t-1}/P_{t-21})}{20}, \quad \lambda = 0.25$$

### 5.2 Phase 2J Level-Smoothing Baselines (`baseline_level`)

Evaluated to confirm Phase 2J Direction A diagnostics relative to global mean:
8. **`RollingMeanLevel(W=5)`:** $\hat{P}_t = \frac{1}{5}\sum_{i=t-5}^{t-1} P_i$.
9. **`RollingMeanLevel(W=20)`:** $\hat{P}_t = \frac{1}{20}\sum_{i=t-20}^{t-1} P_i$.
10. **`RollingMedianLevel(W=5)`:** $\hat{P}_t = \operatorname{median}(P_{t-5}, \dots, P_{t-1})$.
11. **`RollingMedianLevel(W=20)`:** $\hat{P}_t = \operatorname{median}(P_{t-20}, \dots, P_{t-1})$.

### 5.3 Unmodified Phase 2G/2I Continuity Controls (`control_level`)

Executed directly via unmodified `src.ml.walk_forward.walk_forward_evaluate(..., step_size=1, horizon=1, lookback=3)` on sliced partition prefixes using existing `src/ml` classes:
12. **`MeanForecaster(Level)`:** `src.ml.models.MeanForecaster` (expanding mean of raw price levels $P_0 \dots P_{t-1}$).
13. **`LinearRegressionForecaster(Level)`:** `src.ml.regression.LinearRegressionForecaster` (OLS with 7 level/momentum features over `lookback=3`).
14. **`RidgeRegressionForecaster(Level, alpha=1.0)`:** `src.ml.regression.RidgeRegressionForecaster(alpha=1.0)` (L2-regularized level regression with training-fold z-score scaling).

### 5.4 Return-Space Univariate ML Regressors (`ml_return_univariate`)

Trained on expanding history rows $k \in [21, t-1]$ using Group A standardized features ($\tilde{x}_k$ scaled strictly inside fold $t$ via `sklearn.preprocessing.StandardScaler`):
15. **`ReturnLinearRegression`:** OLS $\hat{r}_t = \hat{\beta}_0 + \hat{\beta}^\top \tilde{x}_t$.
16. **`ReturnRidge(alpha=1.0)`:** Ridge ($\alpha = 1.0$) minimizing $\sum_{k=21}^{t-1}(r_k - \beta_0 - \beta^\top \tilde{x}_k)^2 + 1.0\|\beta\|_2^2$.
17. **`ReturnRidge(alpha=10.0)`:** Ridge ($\alpha = 10.0$).
18. **`ReturnRidge(alpha=100.0)`:** Ridge ($\alpha = 100.0$).
19. **`ReturnElasticNet(alpha=0.001, l1=0.5)`:** ElasticNet ($\alpha = 0.001, l_1 = 0.5, \text{max\_iter}=5000$) minimizing $\frac{1}{2N_{\text{train}}}\|r - \beta_0 - \tilde{X}\beta\|_2^2 + \alpha l_1 \|\beta\|_1 + \frac{\alpha(1-l_1)}{2}\|\beta\|_2^2$.
20. **`ReturnElasticNet(alpha=0.01, l1=0.5)`:** ElasticNet ($\alpha = 0.01, l_1 = 0.5, \text{max\_iter}=5000$).

### 5.5 Return-Space Cross-Pair ML Regressors (`ml_return_cross_pair`)

Trained identically on expanding window $[21, t-1]$ over combined **Group A + Group B** standardized features:
21. **`CrossPairReturnRidge(alpha=1.0)`:** Ridge ($\alpha = 1.0$) on Group A + Group B.
22. **`CrossPairReturnRidge(alpha=10.0)`:** Ridge ($\alpha = 10.0$) on Group A + Group B.
23. **`CrossPairReturnRidge(alpha=100.0)`:** Ridge ($\alpha = 100.0$) on Group A + Group B.

---

## 6. Feature Definitions

All features for predicting target return $r_k = \ln(P_k / P_{k-1})$ at index $k \ge 21$ (`warmup = 21`) use **only** prices up to index $k-1$ (`rates[:k]`):

### Group A: Univariate Stationary Return & Volatility Features (11 Features)

1. `ret_lag_1` $= r_{k-1} = \ln(P_{k-1}/P_{k-2})$
2. `ret_lag_2` $= r_{k-2} = \ln(P_{k-2}/P_{k-3})$
3. `ret_lag_3` $= r_{k-3} = \ln(P_{k-3}/P_{k-4})$
4. `ret_mom_5` $= \ln(P_{k-1}/P_{k-6})$ (trailing 5-day cumulative log return)
5. `ret_mom_20` $= \ln(P_{k-1}/P_{k-21})$ (trailing 20-day cumulative log return)
6. `sma_spread_5` $= \ln\!\left(P_{k-1} \big/ \frac{1}{5}\sum_{i=k-5}^{k-1} P_i\right)$
7. `sma_spread_20` $= \ln\!\left(P_{k-1} \big/ \frac{1}{20}\sum_{i=k-20}^{k-1} P_i\right)$
8. `ewm_ret_5` $=$ causal recursive EWMA of $\{r_1, \dots, r_{k-1}\}$ with decay $\alpha = 2 / (5 + 1) = 1/3$
9. `ewm_ret_20` $=$ causal recursive EWMA of $\{r_1, \dots, r_{k-1}\}$ with decay $\alpha = 2 / (20 + 1) = 2/21$
10. `vol_adj_mom_20` $= \dfrac{\text{ret\_mom\_20}}{\sigma_{20}\sqrt{20} + \varepsilon}$, where $\sigma_W$ is sample standard deviation (`ddof=1`) of the trailing $W$ returns and $\varepsilon = 10^{-8}$
11. `vol_ratio_5_20` $= \dfrac{\sigma_5 + \varepsilon}{\sigma_{20} + \varepsilon}$

### Group B: Strictly Lagged Frankfurter Cross-Pair Features (3–4 Features)

Constructed from aligned common ECB date returns at origin $k-1$ (never date $k$):
- **`usd_g10_proxy_ret_1`:** Equal-weighted signed 1-day lagged log return across non-target G10 USD pairs:
  $$\text{Proxy}_{k-1} = \frac{1}{|S|}\sum_{c \in S} s_c \ln\!\left(\frac{P^{(c)}_{k-1}}{P^{(c)}_{k-2}}\right)$$
  with constituents and USD-strength signs `EUR/USD (-1)`, `GBP/USD (-1)`, `USD/JPY (+1)`, `USD/CAD (+1)`, `USD/AUD (+1)` (excluding the target pair itself if present).
- **Pair-specific lagged anchors ($r^{(a)}_{k-1} = \ln(P^{(a)}_{k-1} / P^{(a)}_{k-2})$):**
  - `EUR/USD`: `GBP/USD`, `USD/JPY` (total features: $11 + 1 + 2 = 14$)
  - `USD/INR`: `EUR/USD`, `USD/JPY`, `GBP/USD` (total features: $11 + 1 + 3 = 15$)
  - `GBP/USD`: `EUR/USD`, `EUR/GBP` (total features: $11 + 1 + 2 = 14$)

---

## 7. Chronological Split Boundaries

Following Phase 2I and the Phase 2J proposal (`src.ml.dataset.split_time_series` with `test_fraction=0.15` outer, `150/849` inner), all 3 currency pairs share identical calendar boundaries:

| Partition | Indices (Inclusive) | Observation Count | Date Range | Role in Experiment |
|---|---|---:|---|---|
| **Initial Train** | `0 .. 698` | 699 (70.0%) | `2023-01-02` to `2025-09-25` | Minimum initial history; ML training rows begin after warmup (`21 .. 698`, yielding 678 initial training examples at Validation start) |
| **Validation** | `699 .. 848` | 150 (15.0%) | `2025-09-26` to `2026-04-30` | Expanding-window 1-step-ahead evaluation (`dev_ds = train + val`); used exclusively for deterministic model selection and regime stability checks |
| **Untouched Final Test** | `849 .. 998` | 150 (15.0%) | `2026-05-04` to `2026-11-27` | Frozen evaluation over full expanding history (`train + val + past test steps`); never used for hyperparameter or candidate selection |

---

## 8. Leakage Prevention

Multiple architectural safeguards verified zero lookahead leakage throughout execution:

1. **Pre-Validation Freezing:** All candidate definitions, feature formulas, window lengths ($W \in \{5, 20\}$, warmup $= 21$), Ridge alphas ($\{1.0, 10.0, 100.0\}$), ElasticNet parameters ($\alpha \in \{0.001, 0.01\}, l_1=0.5$), shrinkage factor ($\lambda=0.25$), and selection rule (Validation level MAE $\to$ level RMSE $\to$ candidate parsimony order) were frozen in `run_phase_2k.py` before running Stage 1 or Stage 2.
2. **Strict Prefix Data Slicing (`dev_ds` vs `ds`):** During Validation evaluation, `evaluate_partition_for_all_candidates` received **only** `dev_ds` (`rates[:849]`, `cross_rates[:849]`); final test observations (`indices 849..998`) were completely absent from memory during Stage 1.
3. **Programmatic Future-Perturbation Invariance Assertions:** Prior to evaluating each pair, `verify_zero_lookahead_leakage` perturbed both target rates ($1.5\times$) and all 8 cross-pair rates ($0.5\times$) at `probe_index = 699` (Validation boundary) and `probe_index = 849` (Test boundary) and asserted bitwise feature vector equality (`feat_orig == feat_pert`) for Group A + Group B features. All 6 assertions passed.
4. **Inside-Fold Scaling & Refitting:** At every target fold $t$, a fresh `StandardScaler` (`fit_transform(X_train)` -> `transform(X_next)`) and a `copy.deepcopy` fresh regressor were fitted strictly on rows `[21 .. t-1]`.
5. **Phase 2H Date & Alignment Integrity:** Phase 2H boundary filtering discarded any pre-start API reference date; identical 999-date ECB intersection removed any need to forward-fill or impute missing holidays.
6. **Untouched Production Tree:** All controls used unmodified `src/ml/walk_forward.py` assertions (`wf_res.target_dates == dataset.dates[start:stop]`). Zero parameters were re-tuned after viewing Final Test outputs.

---

## 9. Validation Results

Validation metrics cover `n = 150` expanding 1-step-ahead forecasts (`2025-09-26` to `2026-04-30`). **Selected model** (`*`): lowest Val Level MAE $\to$ RMSE $\to$ candidate order.

### 9.1 EUR/USD Validation (`n = 150`) — Selected: `ZeroReturnPersistence`

| Model Name | Family | Val Level MAE | Val Level RMSE | Val Return MAE | Val Return RMSE | MAE vs Pers (%) | RMSE vs Pers (%) | Dir Acc (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`ZeroReturnPersistence`** * | `baseline_return` | **0.00326333** | **0.00430449** | **0.00279555** | **0.00368694** | **0.0000%** | **0.0000%** | — |
| `ReturnElasticNet(alpha=0.001, l1=0.5)` | `ml_return_univariate` | 0.00327098 | 0.00430963 | 0.00280191 | 0.00369117 | -0.2342% | -0.1194% | 48.00% |
| `ReturnElasticNet(alpha=0.01, l1=0.5)` | `ml_return_univariate` | 0.00327098 | 0.00430963 | 0.00280191 | 0.00369117 | -0.2342% | -0.1194% | 48.00% |
| `SimpleDriftReturn` | `baseline_return` | 0.00327338 | 0.00431059 | 0.00280393 | 0.00369195 | -0.3078% | -0.1418% | 48.00% |
| `ShrinkageDriftReturn(W=20, lam=0.25)` | `baseline_return` | 0.00328946 | 0.00432069 | 0.00281778 | 0.00370064 | -0.8007% | -0.3765% | 46.67% |
| `LinearRegressionForecaster(Level)` | `control_level` | 0.00329555 | 0.00433257 | 0.00282328 | 0.00371073 | -0.9871% | -0.6525% | 52.00% |
| `RidgeRegressionForecaster(Level, alpha=1.0)` | `control_level` | 0.00329749 | 0.00433880 | 0.00282480 | 0.00371569 | -1.0466% | -0.7971% | 51.33% |
| `ReturnRidge(alpha=100.0)` | `ml_return_univariate` | 0.00330742 | 0.00433884 | 0.00283286 | 0.00371520 | -1.3509% | -0.7981% | 50.00% |
| `CrossPairReturnRidge(alpha=100.0)` | `ml_return_cross_pair` | 0.00331876 | 0.00433688 | 0.00284266 | 0.00371389 | -1.6985% | -0.7525% | 48.67% |
| `ReturnRidge(alpha=10.0)` | `ml_return_univariate` | 0.00332338 | 0.00435956 | 0.00284660 | 0.00373298 | -1.8400% | -1.2795% | 48.00% |
| `ReturnRidge(alpha=1.0)` | `ml_return_univariate` | 0.00333118 | 0.00437091 | 0.00285335 | 0.00374279 | -2.0792% | -1.5430% | 46.67% |
| `ReturnLinearRegression` | `ml_return_univariate` | 0.00333453 | 0.00437452 | 0.00285623 | 0.00374590 | -2.1817% | -1.6270% | 46.00% |
| `RollingMedianReturn(W=20)` | `baseline_return` | 0.00333739 | 0.00442769 | 0.00285892 | 0.00379277 | -2.2693% | -2.8622% | 52.67% |
| `CrossPairReturnRidge(alpha=10.0)` | `ml_return_cross_pair` | 0.00334975 | 0.00437015 | 0.00286924 | 0.00374245 | -2.6480% | -1.5255% | 44.00% |
| `CrossPairReturnRidge(alpha=1.0)` | `ml_return_cross_pair` | 0.00336335 | 0.00438608 | 0.00288095 | 0.00375618 | -3.0648% | -1.8955% | 43.33% |
| `RollingMeanReturn(W=20)` | `baseline_return` | 0.00341500 | 0.00442668 | 0.00292470 | 0.00379095 | -4.6477% | -2.8387% | 46.67% |
| `RollingMeanReturn(W=5)` | `baseline_return` | 0.00372635 | 0.00479858 | 0.00319141 | 0.00410848 | -14.1885% | -11.4786% | 42.67% |
| `RollingMedianReturn(W=5)` | `baseline_return` | 0.00380962 | 0.00484062 | 0.00326341 | 0.00414544 | -16.7401% | -12.4553% | 43.33% |
| `RollingMeanLevel(W=5)` | `baseline_level` | 0.00514613 | 0.00635536 | 0.00440501 | 0.00543253 | -57.6956% | -47.6451% | 46.67% |
| `RollingMedianLevel(W=5)` | `baseline_level` | 0.00538867 | 0.00673615 | 0.00461276 | 0.00575674 | -65.1277% | -56.4913% | 46.27% (134) |
| `RollingMeanLevel(W=20)` | `baseline_level` | 0.00812507 | 0.01028524 | 0.00695485 | 0.00879834 | -148.9806% | -138.9423% | 56.67% |
| `RollingMedianLevel(W=20)` | `baseline_level` | 0.00843233 | 0.01090375 | 0.00721787 | 0.00932777 | -158.3963% | -153.3114% | 58.00% |
| `MeanForecaster(Level)` | `control_level` | 0.06890355 | 0.06977214 | 0.06079767 | 0.06152372 | -2011.4470% | -1520.9168% | 52.00% |

*Validation Regime Stability (median 20-day trailing vol `0.00337476`):* `ZeroReturnPersistence` low-vol MAE `0.00288400` (`n=75`), high-vol MAE `0.00364267` (`n=75`).

### 9.2 USD/INR Validation (`n = 150`) — Selected: `ReturnElasticNet(alpha=0.001, l1=0.5)`

| Model Name | Family | Val Level MAE | Val Level RMSE | Val Return MAE | Val Return RMSE | MAE vs Pers (%) | RMSE vs Pers (%) | Dir Acc (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`ReturnElasticNet(alpha=0.001, l1=0.5)`** * | `ml_return_univariate` | **0.21499476** | **0.30842448** | **0.00235757** | **0.00337953** | **+0.8022%** | **+0.4443%** | 56.67% |
| `ReturnElasticNet(alpha=0.01, l1=0.5)` | `ml_return_univariate` | 0.21499476 | 0.30842448 | 0.00235757 | 0.00337953 | +0.8022% | +0.4443% | 56.67% |
| `SimpleDriftReturn` | `baseline_return` | 0.21525569 | 0.30861804 | 0.00236042 | 0.00338165 | +0.6818% | +0.3818% | 56.67% |
| `RidgeRegressionForecaster(Level, alpha=1.0)` | `control_level` | 0.21606422 | 0.31029213 | 0.00236920 | 0.00339935 | +0.3087% | -0.1585% | 51.33% |
| `LinearRegressionForecaster(Level)` | `control_level` | 0.21648330 | 0.31100637 | 0.00237461 | 0.00340891 | +0.1154% | -0.3891% | 54.67% |
| `ZeroReturnPersistence` | `baseline_return` | 0.21673333 | 0.30980101 | 0.00237657 | 0.00339453 | 0.0000% | 0.0000% | — |
| `ShrinkageDriftReturn(W=20, lam=0.25)` | `baseline_return` | 0.21703656 | 0.31120706 | 0.00237981 | 0.00341004 | -0.1399% | -0.4539% | 48.32% (149) |
| `RollingMedianReturn(W=20)` | `baseline_return` | 0.21721261 | 0.31579862 | 0.00238102 | 0.00345830 | -0.2211% | -1.9360% | 50.00% (132) |
| `CrossPairReturnRidge(alpha=100.0)` | `ml_return_cross_pair` | 0.21738129 | 0.30944268 | 0.00238375 | 0.00338960 | -0.2990% | +0.1157% | 50.00% |
| `ReturnRidge(alpha=100.0)` | `ml_return_univariate` | 0.21745391 | 0.30970190 | 0.00238457 | 0.00339241 | -0.3325% | +0.0320% | 51.33% |
| `ReturnRidge(alpha=10.0)` | `ml_return_univariate` | 0.21822708 | 0.31060775 | 0.00239314 | 0.00340219 | -0.6892% | -0.2604% | 50.67% |
| `CrossPairReturnRidge(alpha=10.0)` | `ml_return_cross_pair` | 0.21828511 | 0.31017851 | 0.00239368 | 0.00339725 | -0.7160% | -0.1219% | 50.67% |
| `CrossPairReturnRidge(alpha=1.0)` | `ml_return_cross_pair` | 0.21836455 | 0.31096236 | 0.00239452 | 0.00340567 | -0.7526% | -0.3749% | 51.33% |
| `ReturnRidge(alpha=1.0)` | `ml_return_univariate` | 0.21851762 | 0.31143711 | 0.00239632 | 0.00341119 | -0.8233% | -0.5281% | 51.33% |
| `ReturnLinearRegression` | `ml_return_univariate` | 0.21864553 | 0.31185511 | 0.00239772 | 0.00341572 | -0.8823% | -0.6630% | 50.67% |
| `RollingMeanReturn(W=20)` | `baseline_return` | 0.22096154 | 0.31963260 | 0.00242265 | 0.00350175 | -1.9509% | -3.1735% | 48.32% (149) |
| `RollingMedianReturn(W=5)` | `baseline_return` | 0.23247544 | 0.33582400 | 0.00254955 | 0.00367776 | -7.2634% | -8.3999% | 48.59% (142) |
| `RollingMeanReturn(W=5)` | `baseline_return` | 0.24148342 | 0.34130019 | 0.00265102 | 0.00374273 | -11.4196% | -10.1676% | 47.97% (148) |
| `RollingMeanLevel(W=5)` | `baseline_level` | 0.34600000 | 0.47336633 | 0.00378826 | 0.00516439 | -59.6432% | -52.7969% | 46.98% (149) |
| `RollingMedianLevel(W=5)` | `baseline_level` | 0.35833333 | 0.49878987 | 0.00392543 | 0.00545169 | -65.3337% | -61.0033% | 45.38% (119) |
| `RollingMeanLevel(W=20)` | `baseline_level` | 0.60906333 | 0.76935265 | 0.00669125 | 0.00840265 | -181.0197% | -148.3377% | 46.00% |
| `RollingMedianLevel(W=20)` | `baseline_level` | 0.64703333 | 0.83292447 | 0.00711049 | 0.00910334 | -198.5389% | -168.8579% | 44.30% (149) |
| `MeanForecaster(Level)` | `control_level` | 6.14089762 | 6.33604908 | 0.06990227 | 0.07190767 | -2733.3886% | -1945.1996% | 39.33% |

*Validation Regime Stability (median 20-day trailing vol `0.00302505`):* `ReturnElasticNet(alpha=0.001, l1=0.5)` improved Persistence in both halves — low-vol MAE `0.20400468` vs `0.20493333` (`+0.4531%`, `n=75`), high-vol MAE `0.22598484` vs `0.22853333` (`+1.1152%`, `n=75`) — reflecting consistent INR depreciation drift during the validation period before final test.

### 9.3 GBP/USD Validation (`n = 150`) — Selected: `RidgeRegressionForecaster(Level, alpha=1.0)`

| Model Name | Family | Val Level MAE | Val Level RMSE | Val Return MAE | Val Return RMSE | MAE vs Pers (%) | RMSE vs Pers (%) | Dir Acc (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`RidgeRegressionForecaster(Level, alpha=1.0)`** * | `control_level` | **0.00430865** | 0.00560274 | **0.00321625** | 0.00417847 | **+0.0777%** | -0.3746% | 54.67% |
| `ZeroReturnPersistence` | `baseline_return` | 0.00431200 | **0.00558183** | 0.00321895 | **0.00416328** | 0.0000% | **0.0000%** | — |
| `LinearRegressionForecaster(Level)` | `control_level` | 0.00431374 | 0.00559815 | 0.00322015 | 0.00417527 | -0.0404% | -0.2923% | 54.67% |
| `ReturnElasticNet(alpha=0.001, l1=0.5)` | `ml_return_univariate` | 0.00431816 | 0.00558614 | 0.00322343 | 0.00416629 | -0.1428% | -0.0773% | 49.33% |
| `ReturnElasticNet(alpha=0.01, l1=0.5)` | `ml_return_univariate` | 0.00431816 | 0.00558614 | 0.00322343 | 0.00416629 | -0.1428% | -0.0773% | 49.33% |
| `SimpleDriftReturn` | `baseline_return` | 0.00432050 | 0.00558702 | 0.00322513 | 0.00416688 | -0.1972% | -0.0931% | 49.33% |
| `ShrinkageDriftReturn(W=20, lam=0.25)` | `baseline_return` | 0.00432847 | 0.00559472 | 0.00323121 | 0.00417263 | -0.3820% | -0.2310% | 49.33% |
| `ReturnRidge(alpha=100.0)` | `ml_return_univariate` | 0.00437594 | 0.00563697 | 0.00326613 | 0.00420385 | -1.4828% | -0.9879% | 48.00% |
| `CrossPairReturnRidge(alpha=100.0)` | `ml_return_cross_pair` | 0.00438066 | 0.00564474 | 0.00326972 | 0.00420987 | -1.5923% | -1.1271% | 47.33% |
| `ReturnRidge(alpha=10.0)` | `ml_return_univariate` | 0.00440610 | 0.00566346 | 0.00328866 | 0.00422367 | -2.1822% | -1.4624% | 48.67% |
| `CrossPairReturnRidge(alpha=10.0)` | `ml_return_cross_pair` | 0.00441145 | 0.00567625 | 0.00329278 | 0.00423361 | -2.3065% | -1.6915% | 44.00% |
| `ReturnRidge(alpha=1.0)` | `ml_return_univariate` | 0.00442250 | 0.00568108 | 0.00330098 | 0.00423696 | -2.5627% | -1.7781% | 51.33% |
| `ReturnLinearRegression` | `ml_return_univariate` | 0.00442376 | 0.00568332 | 0.00330193 | 0.00423868 | -2.5917% | -1.8182% | 51.33% |
| `RollingMeanReturn(W=20)` | `baseline_return` | 0.00442614 | 0.00570445 | 0.00330397 | 0.00425390 | -2.6471% | -2.1968% | 49.33% |
| `CrossPairReturnRidge(alpha=1.0)` | `ml_return_cross_pair` | 0.00442729 | 0.00569516 | 0.00330469 | 0.00424787 | -2.6738% | -2.0303% | 46.67% |
| `RollingMedianReturn(W=20)` | `baseline_return` | 0.00448196 | 0.00577159 | 0.00334614 | 0.00430463 | -3.9416% | -3.3996% | 47.33% |
| `RollingMeanReturn(W=5)` | `baseline_return` | 0.00493005 | 0.00614515 | 0.00367899 | 0.00458048 | -14.3334% | -10.0921% | 43.33% |
| `RollingMedianReturn(W=5)` | `baseline_return` | 0.00503801 | 0.00633391 | 0.00375914 | 0.00471981 | -16.8369% | -13.4738% | 46.67% |
| `RollingMeanLevel(W=5)` | `baseline_level` | 0.00597027 | 0.00777560 | 0.00445473 | 0.00579159 | -38.4570% | -39.3021% | 56.00% |
| `RollingMedianLevel(W=5)` | `baseline_level` | 0.00620733 | 0.00817537 | 0.00463205 | 0.00609038 | -43.9549% | -46.4640% | 57.72% (123) |
| `RollingMeanLevel(W=20)` | `baseline_level` | 0.01072717 | 0.01275787 | 0.00800605 | 0.00951350 | -148.7747% | -128.5607% | 51.33% |
| `RollingMedianLevel(W=20)` | `baseline_level` | 0.01100467 | 0.01342427 | 0.00821102 | 0.01000630 | -155.2103% | -140.4995% | 51.33% |
| `MeanForecaster(Level)` | `control_level` | 0.05858069 | 0.06044454 | 0.04464797 | 0.04600559 | -1258.5503% | -982.8808% | 50.67% |

*Validation Regime Stability (median 20-day trailing vol `0.00383307`):* `RidgeRegressionForecaster(Level, alpha=1.0)` underperformed Persistence in the low-volatility half (`0.00396364` vs `0.00389333`, `-1.8059%`, `n=75`) and outperformed only in the high-volatility half (`0.00465365` vs `0.00473067`, `+1.6280%`, `n=75`), indicating regime fragility.

---

## 10. Untouched Final Test Results

Final Test metrics cover `n = 150` expanding 1-step-ahead forecasts (`2026-05-04` to `2026-11-27`). Legend: `*` = Validation-selected model; `†` = lowest MAE in Final Test (post-hoc audit only).

### 10.1 EUR/USD Final Test (`n = 150`)

| Model Name | Family | Test Level MAE | Test Level RMSE | Test Return MAE | Test Return RMSE | MAE vs Pers (%) | RMSE vs Pers (%) | Dir Acc (%) | DM Sq Stat | DM Sq p(two) | CW 1-Sided p |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ShrinkageDriftReturn(W=20, lam=0.25)` † | `baseline_return` | **0.00268924** | **0.00354808** | **0.00235840** | **0.00311153** | **+0.0282%** | **+0.3127%** | 51.33% | 0.7214 | 0.4718 | 0.1208 |
| **`ZeroReturnPersistence`** * | `baseline_return` | 0.00269000 | 0.00355920 | 0.00235918 | 0.00312126 | **0.0000%** | **0.0000%** | — | 0.0000 | 1.0000 | N/A (non-nested) |
| `LinearRegressionForecaster(Level)` | `control_level` | 0.00269181 | 0.00356485 | 0.00236113 | 0.00312651 | -0.0675% | -0.1587% | 51.33% | -0.2226 | 0.8242 | N/A (non-nested) |
| `RidgeRegressionForecaster(Level, alpha=1.0)` | `control_level` | 0.00270459 | 0.00357456 | 0.00237226 | 0.00313502 | -0.5424% | -0.4313% | 49.33% | -0.4964 | 0.6203 | N/A (non-nested) |
| `ReturnElasticNet(alpha=0.001, l1=0.5)` | `ml_return_univariate` | 0.00270488 | 0.00356865 | 0.00237205 | 0.00312941 | -0.5530% | -0.2655% | 38.67% | -1.7615 | 0.0802 | 0.9492 |
| `ReturnElasticNet(alpha=0.01, l1=0.5)` | `ml_return_univariate` | 0.00270488 | 0.00356865 | 0.00237205 | 0.00312941 | -0.5530% | -0.2655% | 38.67% | -1.7615 | 0.0802 | 0.9492 |
| `SimpleDriftReturn` | `baseline_return` | 0.00271025 | 0.00357242 | 0.00237673 | 0.00313271 | -0.7529% | -0.3713% | 38.67% | -1.8289 | 0.0694 | 0.9519 |
| `ReturnRidge(alpha=100.0)` | `ml_return_univariate` | 0.00272617 | 0.00357361 | 0.00239041 | 0.00313256 | -1.3445% | -0.4049% | 45.33% | -0.5236 | 0.6013 | 0.4220 |
| `ReturnLinearRegression` | `ml_return_univariate` | 0.00272878 | 0.00358470 | 0.00239234 | 0.00314168 | -1.4416% | -0.7164% | 45.33% | -0.7913 | 0.4300 | 0.4972 |
| `ReturnRidge(alpha=1.0)` | `ml_return_univariate` | 0.00272983 | 0.00358523 | 0.00239327 | 0.00314216 | -1.4807% | -0.7313% | 45.33% | -0.8134 | 0.4173 | 0.5075 |
| `ReturnRidge(alpha=10.0)` | `ml_return_univariate` | 0.00272988 | 0.00358278 | 0.00239343 | 0.00314015 | -1.4827% | -0.6623% | 46.67% | -0.7631 | 0.4466 | 0.4925 |
| `RollingMedianReturn(W=20)` | `baseline_return` | 0.00273085 | 0.00361853 | 0.00239536 | 0.00317533 | -1.5185% | -1.6667% | 55.33% | -0.8165 | 0.4155 | N/A (non-nested) |
| `CrossPairReturnRidge(alpha=100.0)` | `ml_return_cross_pair` | 0.00273526 | 0.00357484 | 0.00239842 | 0.00313345 | -1.6825% | -0.4392% | 46.00% | -0.5091 | 0.6114 | 0.4284 |
| `CrossPairReturnRidge(alpha=10.0)` | `ml_return_cross_pair` | 0.00274545 | 0.00358434 | 0.00240721 | 0.00314135 | -2.0612% | -0.7063% | 44.67% | -0.7265 | 0.4687 | 0.4811 |
| `CrossPairReturnRidge(alpha=1.0)` | `ml_return_cross_pair` | 0.00274665 | 0.00358765 | 0.00240817 | 0.00314410 | -2.1061% | -0.7992% | 45.33% | -0.8015 | 0.4241 | 0.5033 |
| `RollingMeanReturn(W=20)` | `baseline_return` | 0.00275190 | 0.00360287 | 0.00241316 | 0.00316056 | -2.3009% | -1.2269% | 51.33% | -0.7165 | 0.4748 | N/A (non-nested) |
| `RollingMedianReturn(W=5)` | `baseline_return` | 0.00288137 | 0.00385575 | 0.00252792 | 0.00338739 | -7.1142% | -8.3317% | 54.17% (144) | -1.6640 | 0.0982 | N/A (non-nested) |
| `RollingMeanReturn(W=5)` | `baseline_return` | 0.00289434 | 0.00380979 | 0.00253765 | 0.00334087 | -7.5961% | -7.0406% | 52.00% | -2.7105 | 0.0075 | N/A (non-nested) |
| `RollingMeanLevel(W=5)` | `baseline_level` | 0.00415107 | 0.00535931 | 0.00363495 | 0.00470096 | -54.3147% | -50.5760% | 46.67% | -4.0156 | 0.0001 | N/A (non-nested) |
| `RollingMedianLevel(W=5)` | `baseline_level` | 0.00437000 | 0.00565691 | 0.00382523 | 0.00495661 | -62.4535% | -58.9374% | 46.97% (132) | -4.2946 | 0.0000 | N/A (non-nested) |
| `RollingMeanLevel(W=20)` | `baseline_level` | 0.00860350 | 0.01069252 | 0.00754285 | 0.00939680 | -219.8327% | -200.4189% | 44.97% (149) | -4.1801 | 0.0000 | N/A (non-nested) |
| `RollingMedianLevel(W=20)` | `baseline_level` | 0.00883733 | 0.01126086 | 0.00774504 | 0.00989518 | -228.5254% | -216.3870% | 47.97% (148) | -4.0945 | 0.0001 | N/A (non-nested) |
| `MeanForecaster(Level)` | `control_level` | 0.03593865 | 0.04072583 | 0.03179107 | 0.03595136 | -1236.0092% | -1044.2397% | 56.00% | -6.2956 | 0.0000 | N/A (non-nested) |

### 10.2 USD/INR Final Test (`n = 150`)

| Model Name | Family | Test Level MAE | Test Level RMSE | Test Return MAE | Test Return RMSE | MAE vs Pers (%) | RMSE vs Pers (%) | Dir Acc (%) | DM Sq Stat | DM Sq p(two) | CW 1-Sided p |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ShrinkageDriftReturn(W=20, lam=0.25)` † | `baseline_return` | **0.22042342** | 0.30486851 | **0.00231700** | 0.00320484 | **+0.2910%** | -0.1269% | 47.97% (148) | -0.2573 | 0.7973 | 0.4770 |
| `ZeroReturnPersistence` | `baseline_return` | 0.22106667 | **0.30448207** | 0.00232362 | **0.00320101** | 0.0000% | **0.0000%** | — | 0.0000 | 1.0000 | N/A (non-nested) |
| `SimpleDriftReturn` | `baseline_return` | 0.22231189 | 0.30550373 | 0.00233663 | 0.00321162 | -0.5633% | -0.3355% | 46.00% | -0.8599 | 0.3912 | 0.7137 |
| **`ReturnElasticNet(alpha=0.001, l1=0.5)`** * | `ml_return_univariate` | 0.22252620 | 0.30567779 | 0.00233888 | 0.00321343 | **-0.6602%** | **-0.3927%** | 46.00% | -0.8893 | 0.3753 | 0.7103 |
| `ReturnElasticNet(alpha=0.01, l1=0.5)` | `ml_return_univariate` | 0.22252620 | 0.30567779 | 0.00233888 | 0.00321343 | -0.6602% | -0.3927% | 46.00% | -0.8893 | 0.3753 | 0.7103 |
| `LinearRegressionForecaster(Level)` | `control_level` | 0.22253694 | 0.31079634 | 0.00233897 | 0.00326663 | -0.6651% | -2.0738% | 48.00% | -1.2205 | 0.2242 | N/A (non-nested) |
| `RollingMeanReturn(W=20)` | `baseline_return` | 0.22510345 | 0.31164337 | 0.00236644 | 0.00327531 | -1.8260% | -2.3520% | 47.97% (148) | -1.2255 | 0.2223 | N/A (non-nested) |
| `RollingMedianReturn(W=20)` | `baseline_return` | 0.22588381 | 0.31648611 | 0.00237416 | 0.00332554 | -2.1790% | -3.9424% | 49.60% (125) | -1.4861 | 0.1394 | N/A (non-nested) |
| `CrossPairReturnRidge(alpha=100.0)` | `ml_return_cross_pair` | 0.22748654 | 0.30940300 | 0.00239115 | 0.00325316 | -2.9040% | -1.6162% | 40.00% | -1.6105 | 0.1094 | 0.8324 |
| `RidgeRegressionForecaster(Level, alpha=1.0)` | `control_level` | 0.22796029 | 0.31114798 | 0.00239562 | 0.00326927 | -3.1183% | -2.1893% | 48.00% | -1.4356 | 0.1532 | N/A (non-nested) |
| `ReturnRidge(alpha=100.0)` | `ml_return_univariate` | 0.22840989 | 0.30960821 | 0.00240089 | 0.00325531 | -3.3217% | -1.6836% | 41.33% | -1.7186 | 0.0878 | 0.8536 |
| `CrossPairReturnRidge(alpha=10.0)` | `ml_return_cross_pair` | 0.22925024 | 0.31145279 | 0.00240966 | 0.00327470 | -3.7019% | -2.2894% | 40.67% | -1.8716 | 0.0632 | 0.8839 |
| `ReturnRidge(alpha=10.0)` | `ml_return_univariate` | 0.23021988 | 0.31162454 | 0.00241989 | 0.00327652 | -4.1405% | -2.3458% | 41.33% | -1.9692 | 0.0508 | 0.9028 |
| `CrossPairReturnRidge(alpha=1.0)` | `ml_return_cross_pair` | 0.23035875 | 0.31302602 | 0.00242129 | 0.00329119 | -4.2033% | -2.8061% | 41.33% | -2.1080 | 0.0367 | 0.9217 |
| `ReturnRidge(alpha=1.0)` | `ml_return_univariate` | 0.23127257 | 0.31318844 | 0.00243091 | 0.00329291 | -4.6167% | -2.8594% | 42.00% | -2.1872 | 0.0303 | 0.9344 |
| `ReturnLinearRegression` | `ml_return_univariate` | 0.23163217 | 0.31366906 | 0.00243467 | 0.00329796 | -4.7793% | -3.0173% | 42.00% | -2.2496 | 0.0259 | 0.9417 |
| `RollingMedianReturn(W=5)` | `baseline_return` | 0.24954595 | 0.33399210 | 0.00262325 | 0.00350954 | -12.8827% | -9.6919% | 51.52% (132) | -1.9054 | 0.0587 | N/A (non-nested) |
| `RollingMeanReturn(W=5)` | `baseline_return` | 0.25338084 | 0.33433841 | 0.00266481 | 0.00351653 | -14.6174% | -9.8056% | 46.62% (148) | -3.6722 | 0.0003 | N/A (non-nested) |
| `RollingMeanLevel(W=5)` | `baseline_level` | 0.37962667 | 0.45523169 | 0.00398792 | 0.00478237 | -71.7250% | -49.5102% | 42.28% (149) | -4.1641 | 0.0001 | N/A (non-nested) |
| `RollingMedianLevel(W=5)` | `baseline_level` | 0.39353333 | 0.48407506 | 0.00413312 | 0.00508048 | -78.0157% | -58.9831% | 41.22% (131) | -3.9454 | 0.0001 | N/A (non-nested) |
| `RollingMedianLevel(W=20)` | `baseline_level` | 0.67936667 | 0.81865347 | 0.00714640 | 0.00862196 | -207.3130% | -168.8675% | 44.00% | -4.8348 | 0.0000 | N/A (non-nested) |
| `RollingMeanLevel(W=20)` | `baseline_level` | 0.68326667 | 0.80694371 | 0.00718534 | 0.00849622 | -209.0772% | -165.0217% | 44.00% | -4.9092 | 0.0000 | N/A (non-nested) |
| `MeanForecaster(Level)` | `control_level` | 9.20594107 | 9.27289447 | 0.10164975 | 0.10236294 | -4064.3280% | -2945.4648% | 47.33% | -24.0052 | 0.0000 | N/A (non-nested) |

### 10.3 GBP/USD Final Test (`n = 150`)

| Model Name | Family | Test Level MAE | Test Level RMSE | Test Return MAE | Test Return RMSE | MAE vs Pers (%) | RMSE vs Pers (%) | Dir Acc (%) | DM Sq Stat | DM Sq p(two) | CW 1-Sided p |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `LinearRegressionForecaster(Level)` † | `control_level` | **0.00328926** | **0.00440147** | **0.00245836** | 0.00328895 | **+1.0253%** | **+0.1368%** | 50.67% | 0.1786 | 0.8585 | N/A (non-nested) |
| **`RidgeRegressionForecaster(Level, alpha=1.0)`** * | `control_level` | 0.00329149 | 0.00440748 | 0.00245999 | 0.00329340 | **+0.9583%** | **+0.0005%** | 51.33% | 0.0006 | 0.9995 | N/A (non-nested) |
| `CrossPairReturnRidge(alpha=100.0)` | `ml_return_cross_pair` | 0.00330587 | 0.00440189 | 0.00247021 | **0.00328884** | +0.5254% | +0.1272% | 51.33% | 0.1905 | 0.8492 | 0.1897 |
| `ReturnRidge(alpha=100.0)` | `ml_return_univariate` | 0.00331141 | 0.00440883 | 0.00247429 | 0.00329395 | +0.3588% | -0.0302% | 53.33% | -0.0475 | 0.9621 | 0.2621 |
| `CrossPairReturnRidge(alpha=10.0)` | `ml_return_cross_pair` | 0.00331353 | 0.00441142 | 0.00247583 | 0.00329576 | +0.2951% | -0.0889% | 52.00% | -0.1143 | 0.9091 | 0.2620 |
| `CrossPairReturnRidge(alpha=1.0)` | `ml_return_cross_pair` | 0.00331525 | 0.00441939 | 0.00247715 | 0.00330173 | +0.2432% | -0.2697% | 52.67% | -0.3078 | 0.7586 | 0.3202 |
| `ReturnRidge(alpha=10.0)` | `ml_return_univariate` | 0.00332234 | 0.00442127 | 0.00248233 | 0.00330300 | +0.0298% | -0.3125% | 54.00% | -0.4246 | 0.6717 | 0.3867 |
| `ReturnLinearRegression` | `ml_return_univariate` | 0.00332269 | 0.00442976 | 0.00248272 | 0.00330944 | +0.0192% | -0.5051% | 52.00% | -0.5650 | 0.5729 | 0.4316 |
| `ZeroReturnPersistence` | `baseline_return` | 0.00332333 | 0.00440750 | 0.00248358 | 0.00329329 | 0.0000% | 0.0000% | — | 0.0000 | 1.0000 | N/A (non-nested) |
| `ReturnRidge(alpha=1.0)` | `ml_return_univariate` | 0.00332437 | 0.00442942 | 0.00248391 | 0.00330912 | -0.0313% | -0.4974% | 50.00% | -0.5886 | 0.5570 | 0.4435 |
| `ReturnElasticNet(alpha=0.001, l1=0.5)` | `ml_return_univariate` | 0.00333574 | 0.00441775 | 0.00249269 | 0.00330084 | -0.3732% | -0.2326% | 46.00% | -1.0364 | 0.3017 | 0.8101 |
| `ReturnElasticNet(alpha=0.01, l1=0.5)` | `ml_return_univariate` | 0.00333574 | 0.00441775 | 0.00249269 | 0.00330084 | -0.3732% | -0.2326% | 46.00% | -1.0364 | 0.3017 | 0.8101 |
| `SimpleDriftReturn` | `baseline_return` | 0.00333972 | 0.00442108 | 0.00249561 | 0.00330329 | -0.4930% | -0.3080% | 46.00% | -1.0367 | 0.3015 | 0.7963 |
| `ShrinkageDriftReturn(W=20, lam=0.25)` | `baseline_return` | 0.00336487 | 0.00442614 | 0.00251460 | 0.00330720 | -1.2499% | -0.4229% | 44.00% | -1.1488 | 0.2525 | 0.7815 |
| `RollingMedianReturn(W=20)` | `baseline_return` | 0.00350563 | 0.00453510 | 0.00261922 | 0.00338774 | -5.4853% | -2.8950% | 45.33% | -1.8698 | 0.0635 | N/A (non-nested) |
| `RollingMeanReturn(W=20)` | `baseline_return` | 0.00352314 | 0.00455056 | 0.00263265 | 0.00340029 | -6.0121% | -3.2459% | 44.00% | -2.2482 | 0.0260 | N/A (non-nested) |
| `RollingMeanReturn(W=5)` | `baseline_return` | 0.00368459 | 0.00476448 | 0.00275243 | 0.00355909 | -10.8702% | -8.0994% | 45.33% | -3.4342 | 0.0008 | N/A (non-nested) |
| `RollingMedianReturn(W=5)` | `baseline_return` | 0.00373475 | 0.00479498 | 0.00278975 | 0.00358211 | -12.3795% | -8.7914% | 45.95% (148) | -3.0608 | 0.0026 | N/A (non-nested) |
| `RollingMeanLevel(W=5)` | `baseline_level` | 0.00542360 | 0.00664844 | 0.00405327 | 0.00497066 | -63.1976% | -50.8436% | 48.99% (149) | -5.1600 | 0.0000 | N/A (non-nested) |
| `RollingMedianLevel(W=5)` | `baseline_level` | 0.00546933 | 0.00689698 | 0.00408633 | 0.00515444 | -64.5737% | -56.4827% | 48.03% (127) | -5.0393 | 0.0000 | N/A (non-nested) |
| `RollingMeanLevel(W=20)` | `baseline_level` | 0.00974717 | 0.01157347 | 0.00728902 | 0.00866547 | -193.2949% | -162.5857% | 50.67% | -5.1060 | 0.0000 | N/A (non-nested) |
| `RollingMedianLevel(W=20)` | `baseline_level` | 0.00988267 | 0.01198040 | 0.00739172 | 0.00897287 | -197.3721% | -171.8183% | 50.34% (149) | -4.5629 | 0.0000 | N/A (non-nested) |
| `MeanForecaster(Level)` | `control_level` | 0.04740242 | 0.04954527 | 0.03601016 | 0.03759892 | -1326.3516% | -1024.1124% | 53.33% | -9.8560 | 0.0000 | N/A (non-nested) |

---

## 11. Statistical Diagnostics

### 11.1 Test Methodology & Nesting Boundaries

- **Autocorrelation-Consistent Variance:** Loss differentials and Clark–West series used Newey–West HAC standard errors with Bartlett weights $w_\ell = 1 - \ell / (L + 1)$ and truncation lag $L = \lfloor 150^{1/3} \rfloor = 5$ (conservative fallback to sample variance $\gamma_0$ if negative autocovariance yields $\hat{V} \le 0$). Two-sided and one-sided p-values used Student-$t_{149}$ critical values (Harvey, Leybourne & Newbold, 1997).
- **Diebold–Mariano (1995):** Computed over level squared errors ($d_t = e_{\text{pers},t}^2 - e_{\text{cand},t}^2$) and level absolute errors ($|e_{\text{pers},t}| - |e_{\text{cand},t}|$). Positive DM statistic favors Candidate; negative statistic favors Persistence.
- **Clark–West (2007) Selective Application:** Applied **strictly** to models that mathematically nest zero-return Persistence ($r_t = 0$), i.e., `SimpleDriftReturn`, `ShrinkageDriftReturn(W=20, lam=0.25)`, Group A return models, and Group B cross-pair Ridge models. Explicitly marked **`N/A (non-nested)`** for `RollingMean*`, `RollingMedian*`, and raw level-space controls (`MeanForecaster`, `LinearRegressionForecaster`, `RidgeRegressionForecaster`) because non-zero rolling window means/medians and raw price regressions over `{P_{t-1}..P_{t-3}}` do not collapse to $r_t = 0$ via parameter constraints alone.

### 11.2 Key Diagnostic Findings on Final Test

1. **Zero Statistically Significant Improvements Across All 23 Models & All 3 Pairs:**
   - The smallest Final Test Clark–West one-sided level p-value across every candidate/pair was **`p = 0.1208`** (`EUR/USD`, `ShrinkageDriftReturn(W=20, lam=0.25)`), followed by `p = 0.1897` (`GBP/USD`, `CrossPairReturnRidge(alpha=100.0)`). Both fail the `p < 0.05` threshold.
   - For Validation-selected `USD/INR` (`ReturnElasticNet(alpha=0.001, l1=0.5)`), Final Test gave `DM_sq = -0.8893` (`p_two = 0.3753`), `DM_abs = -0.9853` (`p_two = 0.3261`), `CW_level = -0.5555` (`p_one = 0.7103`).
   - For Validation-selected `GBP/USD` (`RidgeRegressionForecaster(Level, alpha=1.0)`), Final Test gave `DM_sq = +0.0006` (`p_two = 0.9995`), `DM_abs = +0.8635` (`p_two = 0.3892`). Near-zero squared-error edge indicates `+0.9583%` MAE improvement stems from minor shrinkage on small moves offset by larger error spikes.
2. **Statistically Significant *Degradations* vs Persistence:**
   - All rolling level smoothers (`W=5, 20`) and `MeanForecaster(Level)` degraded errors vs Persistence at `p < 0.0001` (`DM_sq` from `-3.95` to `-24.01`).
   - On `USD/INR` Final Test, weakly regularized return regressions significantly **underperformed** Persistence on squared error: `ReturnLinearRegression` (`DM_sq = -2.2496`, `p_two = 0.0259`), `ReturnRidge(alpha=1.0)` (`DM_sq = -2.1872`, `p_two = 0.0303`), and `CrossPairReturnRidge(alpha=1.0)` (`DM_sq = -2.1080`, `p_two = 0.0367`).
3. **Directional Accuracy Near Random Walk Coin-Flip:**  
   Across return-space ML models in Final Test, directional accuracy stayed near `38.67%–46.67%` (`EUR/USD`), `40.00%–46.00%` (`USD/INR`), and `46.00%–54.00%` (`GBP/USD`). High validation directional accuracy on `USD/INR` (`56.67%` for `ReturnElasticNet`) collapsed to `46.00%` out-of-sample.

*Supplementary Warning:* Statistical tests measure statistical evidence only; tiny point improvements would not cover realistic bid-ask FX spreads or transaction costs.

---

## 12. Success-Criteria Assessment

Applying the frozen pre-committed Phase 2J criteria on the **untouched Final Test set (`2026-05-04` to `2026-11-27`)**:

| Criterion | Pre-Committed Requirement | `EUR/USD` (`ZeroReturnPersistence`) | `USD/INR` (`ReturnElasticNet(alpha=0.001, l1=0.5)`) | `GBP/USD` (`RidgeRegressionForecaster(Level, alpha=1.0)`) | Best Candidate Post-Hoc Across All 23 Models |
|---|---|---:|---:|---:|---|
| Level MAE Improvement | `>= +2.0%` | `+0.0000%` (**FAIL**) | `-0.6602%` (**FAIL**) | `+0.9583%` (**FAIL**) | Max `+1.0253%` (`GBP/USD`, Level OLS) — **0/3 pass** |
| Level RMSE Improvement | `>= +0.5%` | `+0.0000%` (**FAIL**) | `-0.3927%` (**FAIL**) | `+0.0005%` (**FAIL**) | Max `+0.3127%` (`EUR/USD`, ShrinkageDrift) — **0/3 pass** |
| Statistical Significance | `p < 0.05` (CW nested / DM) | `N/A` (**FAIL**) | `p_CW = 0.7103` (**FAIL**) | `p_DM,sq = 0.9995` (**FAIL**) | Min better `p = 0.1208` (CW) / `0.2359` (DM 1-s) — **0/3 pass** |
| **Pair Overall Status** | Practical + Statistical | **FAILED** | **FAILED** | **FAILED** | **0 / 3 pairs passed (Required `>= 2 / 3`)** |

**Distinction Summary:**
- **Practical Improvement:** Failed (`0/3` pairs). Not a single candidate across baselines, return regressions, cross-pair models, or level controls reached `+2.0%` MAE or `+0.5%` RMSE improvement on any pair.
- **Statistical Evidence:** Failed (`0/3` pairs). Zero candidates achieved `p < 0.05` population outperformance over zero-return Persistence.
- **Stability Across Pairs & Time:** Failed. Validation selection reversed on `USD/INR` (`+0.8022%` Val MAE $\to$ `-0.6602%` Test MAE), failed to beat Persistence on `EUR/USD` validation (`0/22` alternatives won), and fell back to `RidgeRegressionForecaster(Level)` on `GBP/USD` where low-volatility validation already lagged Persistence (`-1.8059%`).

**Final Experiment Verdict:** **`REJECTED (Null H0 Retained)`** (`experiment_succeeded = false`).

---

## 13. Comparison with Phase 2G and Phase 2I

Continuity controls confirm exact methodological parity across phases (`2023-01-02` to `2026-11-27`, 999 observations; 699/150/150 split in Phase 2I & 2K):

| Currency Pair | Phase 2G (`min_train=10`, 989 folds) | Phase 2I Final Test (`n=150`, Level ML) | Phase 2K Final Test (`n=150`, Return ML + Cross-Pair + Controls) |
|---|---|---|---|
| **`EUR/USD`** | **Persistence** won (`MAE = 0.00344722`, `RMSE = 0.00473017`) | **Persistence** won (`MAE = 0.00269000`) | Validation selected **`ZeroReturnPersistence`** (`MAE = 0.00269000`, `RMSE = 0.00355920`). Return ML best: `ReturnRidge(100)` `-1.34%` MAE; post-hoc `ShrinkageDrift` `+0.03%` MAE. |
| **`USD/INR`** | **Persistence** won (`MAE = 0.14286148`, `RMSE = 0.21719114`) | Validation selected `Ridge(Level, 1.0)` (`+0.31%` Val) $\to$ **FAILED** in Test (`0.22796029` vs `0.22106667`, `-3.12%`) | `Ridge(Level, 1.0)` repeated exact `-3.1183%` Test loss. Validation selected `ReturnElasticNet(0.001)` (`+0.80%` Val) $\to$ **FAILED** in Test (`0.22252620`, `-0.66%` MAE). All linear return models lost `-2.90%` to `-4.78%` in Test. |
| **`GBP/USD`** | **Persistence** won (`MAE = 0.00424772`, `RMSE = 0.00570387`) | Validation selected `Ridge(Level, 1.0)` (`+0.08%` Val) $\to$ Test **`+0.96%` MAE** (`0.00329149` vs `0.00332333`), **`+0.0005%` RMSE** | Validation again selected `Ridge(Level, 1.0)` (exact `+0.9583%` Test MAE, `+0.0005%` Test RMSE). All return-space models lost on Validation (`-0.14%` to `-16.84%`); post-hoc `CrossPairReturnRidge(100)` reached `+0.53%` MAE / `+0.13%` RMSE in Test (`p_CW = 0.1897`). |

**Key Structural Diagnosis Across Phases:**
1. **Why Return Regression Eliminated Level Collapse *and* Still Lost to Persistence:** Moving to $r_t = \ln(P_t / P_{t-1})$ fixed the non-stationary drift bias that crushed `MeanForecaster(Level)` (`-1236%` to `-4064%`), **but fitting 11–15 linear technical/cross-pair return weights onto zero-mean noisy FX returns adds finite-sample estimation variance.** Across all 3 pairs, increasing Ridge penalty `alpha` from OLS $\to 1 \to 10 \to 100$ monotonically *reduced* error simply by pushing predicted returns closer to zero (Persistence).
2. **Exact Reproducibility Check:** Every continuity baseline (`ZeroReturnPersistence`, `LinearRegressionForecaster(Level)`, `RidgeRegressionForecaster(Level, alpha=1.0)`) reproduced Phase 2I's exact `final_test` numbers to the decimal place (`EUR/USD 0.00269000`, `USD/INR 0.22106667` / `0.22796029`, `GBP/USD 0.00332333` / `0.00329149`).

---

## 14. Limitations

1. **Over-Regularization in ElasticNet Grid:** Pre-committed `alpha=0.001` and `alpha=0.01` (`l1_ratio=0.5`, corresponding to L1 soft-threshold cutoffs of `0.0005` and `0.005`) yielded bitwise-identical metrics on every pair/partition. Analytically, since daily log-return scale is `~0.0023–0.0042`, standardized feature cross-covariances are likely below `5e-4`, collapsing fitted slopes identically to zero and reducing ElasticNet to an intercept-only expanding mean return (`21..t-1`). Even so, unregularized OLS and Ridge (`alpha in {1, 10, 100}`) spanned weak-to-strong shrinkage and all failed Persistence.
2. **ECB Daily Reference-Rate Fixing Latency & Absence of Intraday/Macro Drivers:** Frankfurter provides ~16:00 CET ECB reference fixings (not executable bid/ask quotes) with no interest-rate differentials, central-bank surprise proxies, or macro/risk factors.
3. **Validation Period Sample Size (`n = 150` per partition):** ~7 trading months per split gives limited protection against macro trend shifts; steady USD/INR depreciation through validation rewarded intercept drift (`+0.80%`), which reversed immediately in test (`-0.66%`).
4. **Equal-Step Evaluation Assumption (`21` Holidays Skipped):** Treating consecutive ECB publication dates equally ignores multi-day weekend/holiday variance accumulation in return volatility/EWMA decay (`vol_ratio_5_20`, `ewm_ret_*`).
5. **Median Flat-Day Ties in Directional Accuracy:** Discrete ties where rolling medians equal $0$ or $P_{t-1}$ reduced `directional_predictions_count` slightly below 150 (`119`–`149`), though all error metrics (`MAE`, `RMSE`, `DM`, `CW`) were computed over all `150` observations.

---

## 15. Reproducibility Information

- **Data Source:** Live Frankfurter API (`https://api.frankfurter.app` via unmodified `src.api.frankfurter.FrankfurterClient`)
- **Retrieval Timestamp (UTC):** `2026-11-27T19:43:48.571950+00:00`
- **Execution Runner:** Temporary standalone script outside repo (`scratch/run_phase_2k.py`, invoked from `C:\Users\DELL\currency-forecast-dashboard`)
- **Runtime Environment:**
  - OS: `Windows-11-10.0.22631-SP0`
  - Python: `3.13.1 (tags/v3.13.1:0671451, Dec  3 2024, 19:06:28) [MSC v.1942 64 bit (AMD64)]`
  - Key Packages: `numpy==2.2.6`, `pandas==2.3.1`, `scikit-learn==1.9.0`, `scipy==1.18.0`, `requests==2.32.4`, `matplotlib==3.10.7`, `streamlit==1.62.0`, `pytest==9.1.1`, `ruff==0.16.9`
- **Random Seed / Determinism:** Deterministic solvers across OLS, Ridge, and ElasticNet (`max_iter=5000`); execution deterministic conditional on immutable ECB historical series (`2023-01-02..2026-11-27`).
- **Execution Runtime:** Total ~28.3s (`EUR/USD` `9.34s`, `USD/INR` `9.46s`, `GBP/USD` `9.46s`).

---

## 16. Final Recommendation

1. **Retain `PersistenceForecaster` as the Default Production Baseline (`No ML Model Promotion`):**  
   Do **not** replace or modify `src/ml/models.py`, `src/ml/regression.py`, or `src/core/forecasting.py` with return-space OLS/Ridge/ElasticNet or G10 cross-pair Ridge models. Phase 2K establishes conclusively across 999 days, 23 frozen configurations, and an untouched 150-day test window that daily Frankfurter technical returns and G10 cross-pair spillovers fail both practical (`>= +2.0%` MAE, `>= +0.5%` RMSE) and statistical (`p < 0.05`) thresholds on `3/3` currency pairs.
2. **Product & Forecasting Service Guidance:**  
   Continue ranking models via transparent chronological validation (`ForecastingService`), keep `PersistenceForecaster` as the primary expectation benchmark for 1-day spot conversion guidance, and avoid presenting minor in-sample or single-split fluctuations (`+0.96%` MAE without RMSE or DM significance on `GBP/USD`, or `+0.80%` validation drift on `USD/INR`) as actionable predictive edge.
3. **Future Research Scope (Only If Explicitly Authorized):**  
   Future modeling experiments should only proceed if **genuinely exogenous, publication-timestamp-aligned macro/carry fundamentals** (e.g., licensed ECB SDMX yield spreads, implied volatility indices, or BIS indices — excluding FRED under Terms of Use restrictions) are introduced, or if focus shifts toward **uncertainty intervals and multi-horizon risk bands** rather than point mean forecasting against the daily FX martingale.
