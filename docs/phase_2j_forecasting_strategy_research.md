# Phase 2J Research Report: Forecasting Strategy & Architectural Investigation

**Project:** Currency Intelligence Agent  
**Repository:** `C:\Users\DELL\currency-forecast-dashboard`  
**Branch:** `feature/currency-intelligence-agent`  
**Date:** `2026-11-28`  
**Phase Type:** Research and Architectural Investigation (No source modifications)

---

## 1. Executive Summary

Across two empirical evaluations (**Phase 2G** and **Phase 2I**) run on daily European Central Bank (ECB) reference exchange rates (`2023-01-02` to `2026-11-27`, `999` observations per pair across `EUR/USD`, `USD/INR`, and `GBP/USD`), the existing univariate regression models (`LinearRegressionForecaster` and `RidgeRegressionForecaster`) failed to demonstrate consistent, practically meaningful out-of-sample predictive superiority over the naive `PersistenceForecaster` baseline.

- **Empirical Evidence from Our Project:**
  - In **Phase 2G** (`989` cumulative expanding-window folds, `min_train_size=10`), `PersistenceForecaster` achieved the lowest MAE and RMSE on all three pairs; Linear and Ridge regression degraded MAE by `-1.45%` to `-4.38%` and RMSE by `-2.29%` to `-7.16%`.
  - In **Phase 2I** (`70%` train / `15%` validation / `15%` untouched final test, `150` test folds), `PersistenceForecaster` won `EUR/USD` in both partitions; `RidgeRegressionForecaster` won validation marginally on `USD/INR` (`+0.31%` MAE) only to lose `-3.12%` MAE (`-2.19%` RMSE) on the untouched test period; and on `GBP/USD` Ridge gained `+0.96%` MAE (`0.0000318` USD/GBP) with near-flat RMSE (`+0.0005%`). `MeanForecaster` trailed drastically across all splits (`-835%` to `-4064%`).
- **Evidence from Peer-Reviewed Literature:**
  - Empirical international macroeconomics (Meese & Rogoff, 1983; Rossi, 2013; Engel, Mark & West, 2007/2008) establishes that the driftless random walk (`Persistence`) is the toughest short-horizon benchmark for floating exchange rates. Furthermore, evaluating nested models over finite samples introduces parameter estimation noise that biases standard mean-squared comparisons unless corrected (Clark & West, 2007).
- **Technical Recommendations (Hypotheses Requiring Experimental Testing):**
  1. **Shift prediction targets from raw price levels to stationary log-returns / first differences anchored at $y_t$**, eliminating raw-level trend extrapolation errors (`USD/INR` `82.78 -> 93.00`) and extreme multicollinearity between `lag_1`, `lag_2`, `lag_3`, and `rolling_mean_3`.
  2. **Expand statistical baselines** with windowed Rolling Mean, Rolling Median, and Windowed/Shrinkage Drift models to distinguish non-stationary global mean bias from short-window adaptive smoothing.
  3. **Test causal cross-pair ECB signals already available inside Frankfurter** (zero new API dependencies, identical ~16:00 CET reference timestamps) before introducing external macroeconomic providers.
  4. **Enforce strict licensing & vintage hygiene before any external macro ingestion** — notably avoiding FRED API for ML training due to the *FRED Services Terms of Use* AI/ML training restriction, preferring open public central-bank feeds (ECB Data Portal SDMX API, BIS SDMX API, ALFRED vintage tracking for conceptual verification).

---

## 2. Current System Diagnosis

### Evidence Classification Legend
Throughout this document, claims are categorized strictly as:
- **[Project Finding]**: Directly observed in repository source code, tests, or Phase 2G/2I outputs.
- **[External Research]**: Documented in peer-reviewed academic literature or official API/institutional specifications.
- **[Recommendation]**: Architectural or modeling proposal derived from engineering analysis.
- **[Hypothesis]**: Unproven empirical expectation requiring formal Phase 2K+ testing.

### 2.1 Codebase Inspection Summary `[Project Finding]`

Inspection of `src/api/`, `src/core/`, `src/ml/`, `app.py`, and `agent-skill/` reveals:
1. **Clean Modular Backend Exists:**
   - `src/api/frankfurter.py`: Resilient HTTP client with exponential-backoff retries (`429`, `5xx`), strict numeric/finite/positive validation, and Phase 2H date-boundary filtering excluding weekend/holiday back-fills prior to `requested_start_date`.
   - `src/core/history.py`: `HistoricalRateService` enforces strict chronological monotonicity and returns immutable `HistoricalRateSeries` without fabricating weekend/holiday dates.
   - `src/ml/dataset.py`: `prepare_time_series_dataset` and `split_time_series` build chronological splits without shuffling.
   - `src/ml/models.py`: `PersistenceForecaster` and `MeanForecaster` provide leakage-free baselines; note `evaluate_model()` (`src/ml/evaluation.py`) evaluates baselines on static multi-step `horizon=len(test)` rather than rolling 1-step-ahead origins.
   - `src/ml/features.py`: `build_feature_dataset` generates 7 lag/rolling features (`lag_1`, `lag_2`, `lag_3`, `rolling_mean_3`, `rolling_std_3`, `rate_change`, `rate_pct_change`) strictly prior to target `t`, and `build_next_step_features` generates the exact matching 7-feature vector at origin `t-1`.
   - `src/ml/regression.py`: `LinearRegressionForecaster` (OLS) and `RidgeRegressionForecaster` (`alpha=1.0`) fit `StandardScaler` strictly on training feature rows and predict `horizon=1`.
   - `src/ml/walk_forward.py`: `walk_forward_evaluate` deep-copies candidate models per fold (`copy.deepcopy(model)`), enforces identical target dates/actuals across models (`WalkForwardComparison`), and executes expanding-window 1-step-ahead validation.
   - `src/core/forecasting.py`: `ForecastingService` orchestrates retrieval, comparison, selection (`MAE -> RMSE -> candidate order`), full-history refit, and `ForecastResult` with `target_date=None` (preventing fabricated publication dates).
   - `src/core/__init__.py`: Uses PEP 562 lazy exports (Phase 2I-S), resolving cross-package cycles between `src.ml` and `src.core`.
2. **Legacy `app.py` Disconnect `[Project Finding]`:**
   - The legacy `app.py` prototype still contains a hardcoded placeholder `API_KEY`, calls unvalidated `freecurrencyapi.com` / `frankfurter.app`, fits a naive linear trend `LinearRegression().fit(range(len(rates)), rates)` over 7 days directly inside Streamlit UI callbacks, and displays raw errors with bare `except:` blocks. It is not yet wired to `src/core/` or `src/ml/`.
   - `agent-skill/currency-intelligence-agent/SKILL.md` is an in-development specification referencing daily ECB reference rates, conversion, history, and next-day forecasts backed by MAE/RMSE metrics.

### 2.2 Why Current ML Models Failed to Beat Persistence `[Project Finding]`

Four structural causes explain why `LinearRegressionForecaster` and `RidgeRegressionForecaster` failed in Phase 2G and Phase 2I:
1. **Target Formulation on Non-Stationary Price Levels:** Both regression models directly predict the raw exchange rate level $y_t$ from raw lag levels (`lag_1`, `lag_2`, `lag_3`, `rolling_mean_3`). When an exchange rate exhibits multi-year drift (e.g., `USD/INR` shifting from `82.78` to `93.00`, +12.3%), OLS extrapolates level intercepts fitted on stale earlier price levels instead of anchoring predictions at $y_{t-1}$ and modeling small stationary innovations.
2. **Feature Collinearity:** Over short daily steps ($|\Delta y_t| / y_{t-1} \approx 0.2\% - 0.5\%$), `lag_1`, `lag_2`, `lag_3`, and `rolling_mean_3` exhibit $> 0.99$ correlation. Standard `LinearRegression` distributes weights erratically across near-collinear levels, turning finite-sample noise into out-of-sample variance.
3. **Small-Sample Fold Instability (`min_train_size=10`):** In Phase 2G (`ForecastingService` default), Fold `0` fits 7 features + intercept (`8` parameters) on just `7` training rows (`10 - 3`), producing severe overfitting early in expanding validation (`-1.45%` to `-4.38%` cumulative MAE loss across 989 folds). Increasing the minimum window to `699` in Phase 2I reduced error inflation (`-3.12%` to `+1.03%`), yet signal-to-noise remained too weak for level-based linear models to beat Persistence reliably.
4. **Absence of Statistical Baselines Between Persistence and Global Mean:** `MeanForecaster` averages rates across all 2023–2026 observations (`-835%` to `-4064%` error), leaving no intermediate adaptive baseline (such as Rolling Mean or Shrinkage Drift) between $y_{t-1}$ (`window=1`) and global $\bar{y}_{1:t-1}$ (`window=all`).

---

## 3. Direction A: Stronger Statistical Baselines

| Baseline Candidate | Mathematical Definition | Min Historical Obs Required | Expected Behavior on FX Series | Overfitting / Instability Risk | Leakage-Free Implementable? | Worth Testing? |
| :--- | :--- | :---: | :--- | :--- | :---: | :---: |
| **Persistence** *(existing)* | $\hat{y}_{t+1} = y_t$ | `1` | Tracks non-stationary levels cleanly; zero bias under martingale/random walk; zero estimation variance `[External Research]`. | **Zero** (0 estimated parameters). | Yes *(implemented)* | **Mandatory Reference** |
| **Historical Mean** *(existing)* | $\hat{y}_{t+1} = \frac{1}{t}\sum_{i=1}^t y_i$ | `1` | Severely lags trending/drifting currencies (`USD/INR`); massive structural bias (`-835%` to `-4064%` in Phase 2G/2I) `[Project Finding]`. | **Low variance, extreme bias** under trend/regime shifts. | Yes *(implemented)* | Keep for continuity; do not expect strong accuracy |
| **Rolling Mean ($W$)** | $\hat{y}_{t+1} = \frac{1}{W}\sum_{i=0}^{W-1} y_{t-i}$ for $W \in \{5, 10, 20\}$ | $W$ | Smooths 1-day microstructure/fixing bounce if temporary mean reversion exists; lags persistent trends proportionally to $W/2$. | **Low** (hyperparameter $W$ must be fixed or chosen solely inside validation). | Yes (slice `rates[-W:]` strictly prior to target). | **Yes** (`W=5, 20`) — directly tests whether short smoothing helps vs $W=1$ Persistence `[Hypothesis]` |
| **Rolling Median ($W$)** | $\hat{y}_{t+1} = \text{median}(y_{t-W+1}, \dots, y_t)$ | $W$ | Robust to isolated single-day spikes/news shocks while adapting like Rolling Mean during quiet regimes. | **Low**; lags trended moves similarly to Rolling Mean. | Yes (slice `rates[-W:]`). | **Yes** (`W=5, 20`) `[Hypothesis]` |
| **Simple Drift** | $\hat{y}_{t+1} = y_t + \frac{y_t - y_1}{t - 1}$ (`Mean` of 1-step changes from origin `1..t`) | `2` | Anchored at $y_t$, adds global average daily drift. May help gently trending pairs (`USD/INR`), but stale early slopes hurt if direction reverses (`EUR/USD`, `GBP/USD`). | **Moderate** over short $t$ or multi-regime horizons (end-point sensitive to $y_1$). | Yes (uses strictly $y_1, y_t, t$). | **Yes** (low complexity benchmark against Persistence) `[Hypothesis]` |
| **Shrinkage / Windowed Drift** | $\hat{y}_{t+1} = y_t + \lambda \cdot \hat{\mu}_{t,W}$, $\hat{\mu}_{t,W} = \frac{y_t - y_{t-W}}{W}$, $\lambda \in [0, 1]$ or thresholded when $|t\text{-stat}(\mu)| > c$ | $W + 1$ (e.g., $W=20, 60$) | Only tilts away from Persistence when trailing trend magnitude justifies estimation variance; nests Persistence cleanly at $\lambda = 0$. | **Moderate** if $W$ and $\lambda$ are tuned on test set; low if $\lambda$ fixed (e.g. $0.25, 0.5$) or selected strictly on validation. | Yes (uses trailing $W+1$ past observations). | **Yes** — tests whether regularized momentum outperforms driftless random walk `[Hypothesis]` |

---

## 4. Direction B: Feature Engineering Investigation

### Diagnosis of Current Feature Set `[Project Finding]`
The 7 features currently computed in `src/ml/features.py` are:
`lag_1`, `lag_2`, `lag_3`, `rolling_mean_3`, `rolling_std_3`, `rate_change`, `rate_pct_change`.
All 7 are strictly causal (computed from $t-3, t-2, t-1$). However, raw price levels (`lag_1..3`, `rolling_mean_3`) dominate OLS/Ridge covariance matrices during trending periods and force models to predict absolute price levels rather than conditional expected daily returns.

### Proposed Feature Evaluation

| Feature Family | Formula (Causal at origin $t-1$) | Past-Only? | Potential Predictive Rationale | Risks | Recommendation |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **1. Return-Based Target & Lagged Returns** | Target: $r_t = \ln(y_t / y_{t-1})$ or $\Delta y_t = y_t - y_{t-1}$; reconstructed forecast: $\hat{y}_t = y_{t-1}\exp(\hat{r}_t)$. Features: $r_{t-1}, r_{t-2}, r_{t-3}, r_{t-5}$. | Yes | Achieves approximate stationarity, removes multi-year price-level drift bias (`USD/INR`), centers zero prediction cleanly on Persistence! | Near-zero daily FX autocorrelation ($|r| \approx 0.01-0.05$) can lead unregularized OLS to fit noise unless strongly regularized. | **High Priority — Test** `[Recommendation]` `[Hypothesis]` |
| **2. Longer Lag Windows ($k=5, 10, 20$)** | Multi-horizon returns $r_{t-1}^{(k)} = \ln(y_{t-1}/y_{t-1-k})$ for $k \in \{5, 10, 20\}$ (weekly/biweekly/monthly business windows). | Yes | Captures medium-term FX momentum or mean reversion without adding collinear individual daily lags $r_{t-1}\dots r_{t-20}$. | Overlaps shorter lags; increases warm-up requirement from 3 to 20+ days (`min_train_size`). | **Test cumulatively (`k=5, 20`)**, do NOT add 20 raw daily lags `[Hypothesis]` |
| **3. Multiple Rolling Spread Ratios** | Relative distance to rolling SMA: $z_{t-1}^{(W)} = \ln\left(\frac{y_{t-1}}{\text{SMA}_W(y_{t-1})}\right)$, $W \in \{5, 20\}$. | Yes | Expresses deviation from short/monthly equilibrium in scale-free log units rather than colinear raw SMA levels. | Can trigger false mean-reversion signals during macro breakouts (`USD/INR`). | **Test** (`W=5, 20` log-spreads) `[Hypothesis]` |
| **4. Rolling Realized Volatility** | $\sigma_{t-1}^{(W)} = \sqrt{\frac{1}{W-1}\sum_{i=1}^W (r_{t-i} - \bar{r})^2}$, $W \in \{5, 20\}$; vol ratio $\sigma^{(5)} / \sigma^{(20)}$. | Yes | Volatility clusters in daily FX. Note: Volatility predicts magnitude of error better than sign of return, but volatility-normalized momentum $\frac{r^{(5)}}{\sigma^{(20)}}$ may stabilize linear weights across calm vs shock regimes. | Directly adding $\sigma$ to a linear mean predictor shifts constant bias randomly unless interacted with return sign. | **Test via volatility-scaled momentum & ratio** rather than raw $\sigma$ level `[Hypothesis]` |
| **5. Momentum & Trend-Strength** | Volatility-adjusted momentum: $m_{t-1}^{(W)} = \frac{\ln(y_{t-1}/y_{t-1-W})}{\sigma_{t-1}^{(W)}\sqrt{W}}$. | Yes | Standardizes drift signal by prevailing noise (`Sharpe-like` trailing $t$-stat), preventing oversized extrapolations in volatile markets. | Requires denominator guard $\sigma > \epsilon$; shrinks feature set robustness if $W$ is very small. | **Test (`W=5, 20`)** `[Hypothesis]` |
| **6. Rolling Median Deviation** | $\ln\left(\frac{y_{t-1}}{\text{median}_W(y_{t-1})}\right)$, $W \in \{5, 20\}$. | Yes | Downweights isolated single-day central bank spikes compared to SMA spread. | Highly correlated (`> 0.9`) with SMA spread ratio; risks collinearity if combined with SMA spread without feature selection. | **Secondary** (test against SMA spread or omit to avoid redundancy) |
| **7. EWMA Return / Trend** | $\text{ewm}_t = \alpha r_t + (1-\alpha)\text{ewm}_{t-1}$ computed strictly over $i \le t-1$ ($\alpha = 2/(W+1)$). | Yes | Smoothly weights recent returns without step discontinuity when old observations exit fixed rolling windows. | Requires sequential warmup initialization across full training prefix per fold (`min_train_size`). | **Test (`W=5, 20` EWMA of log returns)** `[Hypothesis]` |
| **8. Calendar & Gap Features** | Publication gap `gap_days = (date_t - date_{t-1}).days`; day-of-week (`Mon` post-weekend vs `Tue..Fri`). | Yes (origin date $t-1$ & target date *when known* — wait: caveat!) | **Important Causality Caveat:** At genuine forecast origin `t-1` (before market close / when next ECB holiday is unannounced or `target_date=None`), `date_t - date_{t-1}` at runtime is unknown unless only `gap_days_{t-1} = (date_{t-1} - date_{t-2}).days` is used! | Using `date_t` in `ForecastingService` breaks `target_date=None` architecture! Furthermore, daily ECB FX day-of-week anomalies are notoriously weak and prone to spurious data mining. | **Do NOT use target date calendar features**; only optional lagged `prev_gap_days` if volatility-scaling past returns, otherwise omit `[Recommendation]` |

---

## 5. Direction C: External Market Context

`[External Research]` Across international finance literature, fundamentals such as **Taylor rule differentials** (Molodtsova & Papell, 2009) and **panel exchange-rate fundamentals** (Engel, Mark & West, 2007/2008) have shown statistical predictability primarily at monthly/quarterly horizons or in panel settings, whereas **Barbara Rossi (2013, *Journal of Economic Literature*)** emphasizes that instability, high predictor persistence (near-unit roots), and revision distortions invalidate naive short-horizon regressions. Similarly, **Chen, Rogoff & Rossi (2010, *QJE*)** proved that commodity-currency FX predicts commodity prices *far more reliably* than commodity prices predict FX.

### Systematic Evaluation of External Data Sources

| Candidate Context | Potential Providers | Availability & Historical Coverage | Update Frequency & Delay | Licensing / Cost Constraints | Missing Data, Revision & Timezone / Leakage Risks | Recommendation |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Related Currency Pairs (Cross-Pair ECB Basket)** | **Frankfurter API (already integrated!)** (`EUR`, `USD`, `GBP`, `INR`, `JPY`, `CHF`, `AUD`, `CAD`) | Immediate, multi-decade ECB history via existing client | Daily ~16:00 CET (identical ECB schedule) | **MIT software license, zero API key, public central bank rates** | Exact same ECB calendar & 16:00 CET timestamp; zero revisions; zero timezone mismatch! Only requires strict $\le t-1$ lag usage. | **Highest Priority External Feature Experiment** (zero new dependencies/risk) `[Recommendation]` |
| **2. Central-Bank Policy Rates & Differentials** | **ECB Data Portal SDMX API** (`data-api.ecb.europa.eu`), **BIS SDMX API** (`WS_CBPOL`), **FRED** *(restricted!)* | High; decades for US/EUR/UK/India | Step function updated on FOMC/ECB/BoE/RBI meeting days; BIS policy rate dataset updates weekly/monthly | **ECB/BIS:** open programmatic access, no key, research permitted with attribution. **FRED Terms of Use PROHIBIT AI/ML model training!** | **High leakage/timing risk:** Policy decisions occur intraday in different time zones (Fed ~14:00 ET = ~20:00 CET, *after* ECB 16:00 CET FX fixing!). Same-day Fed rate (`DFEDTARU`) leaks future news relative to 16:00 CET! Must enforce strict publication timestamp lag (`t-1` or `t-2`). Also slow step-function near-unit-root behavior impairs OLS `[Rossi, 2013]`. | **Defer to Phase 3+**; use BIS/ECB SDMX (never FRED for ML training); strictly test point-in-time lags `[Recommendation]` |
| **3. Currency Index Movements** | **BIS SDMX** (NEER/REER), **Fed H.10 / FRED** (`DTWEXBGS` — *AI/ML restricted via FRED API*) | High (decades) | Daily/Weekly (Fed H.10 released weekly on Mondays 4:15 PM ET; BIS EER refreshed on scheduled cadence) | Free BIS research use with citation; FRED API disallows ML training & bulk caching | **Publication Delay:** Weekly Fed H.10 release lag (~3–7 days) makes naive date matching lookahead leakage in daily backtests! Note: An equal-weight/GDP-proxy USD basket constructed directly from Frankfurter G10 rates (`EUR`, `GBP`, `JPY`, `CAD`, `AUD`, `CHF`, `SEK`) avoids H.10 release delay cleanly! | **Prefer synthetic Frankfurter lagged G10 USD basket** over lagged H.10/BIS indexes `[Recommendation]` |
| **4. Inflation Differentials & Macro Indicators (CPI, GDP, Output Gap)** | OECD SDMX, IMF Data API, Eurostat, RBI DBIE | Multi-decade | Monthly / Quarterly (2–8 weeks release delay) | Mostly open public statistical terms | **Severe Lookahead & Revision Risk:** CPI/GDP published at date $T + 30\text{d}$ indexed back to month $T$, and GDP is heavily revised later (requiring true point-in-time vintage databases like ALFRED to backtest honestly). Daily forecast variation across 30 identical flat days adds noise `[External Research]`. | **Do NOT use in daily 1-step-ahead forecasting** `[Recommendation]` |
| **5. Commodity Prices (Brent Crude, Gold)** | World Bank Pink Sheet (monthly), Market feeds (commercial APIs) | Monthly free; daily requires commercial vendors | Monthly (free) vs Daily close (paid) | Daily commodity historical feeds typically require commercial licenses / paid keys | Differing market close time zones (NYMEX/ICE vs 16:00 CET); weak causal direction from commodities to short-term FX `[Chen, Rogoff & Rossi, 2010]`. Might be relevant only for INR oil terms-of-trade research if licensed daily feeds existed. | **Do NOT pursue in Phase 2** (cost, alignment, weak daily FX evidence) `[Hypothesis]` |

---

## 6. Leakage and Validation Risks `[Project Finding & External Research]`

1. **Future Fixing / Timezone Leakage:** ECB publishes daily FX rates around 16:00 CET (`10:00 EST` / `15:00 UTC`). Merging any U.S. New York close or 14:00 ET FOMC announcement dated day `t-1` works only because US close `t-1` precedes CET 16:00 on day `t`; merging same-day US market close `t` into predicting ECB fixing `t` leaks future market information!
2. **Release-Date vs. Reference-Period Leakage (Macro Data):** Macro indicators indexed to January 31 may not be released until mid-February or March, and GDP values get revised quarters later. Non-vintage series (unlike St. Louis Fed's **ALFRED** vintage tracking) contaminate backtests with future revisions.
3. **Hyperparameter / Feature Snooping Over Repeated Final Tests:** Reusing the same `2026-05-04 .. 2026-11-27` 15% test partition across Phase 2I, 2K, 2L, etc. gradually converts an "untouched test set" into a secondary tuning set. Therefore, each modeling cycle must limit candidate comparisons cleanly, lock validation selection rules upfront, and test significance rather than picking noisy winners.
4. **Finite-Sample Nested Model Penalty vs. False Positive Selection Noise:**
   - Under `Clark & West (2007)`, nested regression models with irrelevant predictors exhibit inflated finite-sample MSPE purely from estimation variance relative to a zero-parameter random walk.
   - Conversely, repeating searches over dozens of features produces accidental `+0.3%` validation gains (exactly as observed on `USD/INR` `+0.31%` in Phase 2I, which collapsed to `-3.12%` out-of-sample!). Combining strict out-of-sample MAE/RMSE thresholds with `Diebold-Mariano (1995)` / `Clark-West (2007)` test statistics guards against both illusions.
5. **Target Date Fabrication Risk:** Frankfurter daily ECB series exclude weekends and TARGET2 bank holidays. Constructing calendar features requiring `target_date` breaks production forecasting where `ForecastResult.target_date` is `None`.

---

## 7. Recommended Forecasting Strategy `[Recommendation]`

Based on project findings and external research, adopt a disciplined **Minimalist-First Return-Space Strategy**:

1. **Anchor Every Model Around Random Walk (`PersistenceForecaster`):** Reframe forecasting targets as **log-returns $r_t = \ln(y_t / y_{t-1})$** (so predicting $\hat{r}_t = 0$ reproduces `PersistenceForecaster` exactly!). This eliminates raw price-level extrapolation bias and anchors all models cleanly.
2. **Benchmark Against Richer Leakage-Free Baselines First:** Test `RollingMeanForecaster(W=5, 20)`, `RollingMedianForecaster(W=5, 20)`, and `ShrinkageDriftForecaster(W=20)` alongside `PersistenceForecaster` and `MeanForecaster` before expecting ML models to add value.
3. **Evaluate Stationary Causal Features (Single-Pair + Frankfurter Cross-Pair Basket):**
   - Test return-space `Ridge` (`alpha` tuned strictly on validation from a small logarithmic grid, e.g. `{0.1, 1.0, 10.0, 100.0}`) over stationary single-pair return/volatility features (`lagged log-returns`, `5/20d log-SMA spread`, `5/20d realized volatility-scaled momentum`, `EWMA return`).
   - Test cross-pair lagged ECB returns from Frankfurter (e.g., lagged `EUR/USD`, `GBP/USD`, `USD/JPY`, `EUR/CHF` returns when predicting `USD/INR`, strictly at $\le t-1$).
4. **Require Meaningful Practical + Statistical Thresholds:** Never select a complex model in production over `PersistenceForecaster` for a `< 1%` sub-pip difference (such as GBP/USD `+0.96%` MAE / `+0.0005%` RMSE). Require clear validation superiority, untouched test generalization, MAE + RMSE improvement stability, and formal predictive-accuracy test support (`Diebold-Mariano` / `Clark-West`) before retiring Persistence on any pair.

---

## 8. Architecture Recommendations `[Recommendation]`

To preserve modularity and clean separation across consumers while keeping **one shared forecasting backend**:

```
               ┌────────────────────────────┐
               │   Frankfurter API (ECB)    │
               │ (Daily ~16:00 CET Ref Rates│
               │  — NOT executable quotes)  │
               └─────────────┬──────────────┘
                             │ HTTPS JSON
                             ▼
               ┌────────────────────────────┐
               │  Data Acquisition Layer    │
               │   src/api/frankfurter.py   │
               └─────────────┬──────────────┘
                             │ Sorted in-range dict
                             ▼
               ┌────────────────────────────┐
               │  Domain Alignment Layer    │
               │    src/core/history.py     │
               │    src/core/converter.py   │
               └─────────────┬──────────────┘
                             │ HistoricalRateSeries
                             ▼
               ┌────────────────────────────┐
               │   ML Preparation & Models  │
               │  src/ml/{dataset,features, │
               │   models,regression,       │
               │   evaluation,walk_forward} │
               └─────────────┬──────────────┘
                             │
                             ▼
               ┌────────────────────────────┐
               │ Shared Orchestration Layer │
               │   src/core/forecasting.py  │
               │     (ForecastingService)   │
               └──────┬──────────────┬──────┘
                      │              │
       ┌──────────────┘              └──────────────┐
       ▼                                            ▼
┌─────────────────────┐                  ┌────────────────────────┐
│   Streamlit UI      │                  │      Agent Skill       │
│      (app.py)       │                  │ currency-intelligence- │
│  Presentation Only  │                  │      agent (Tools)     │
└─────────────────────┘                  └────────────────────────┘
```

### Key Architectural Invariants
1. **Single Shared Backend:** Both `app.py` (when refactored in a future UI phase) and `agent-skill/currency-intelligence-agent` MUST call `CurrencyConverter`, `HistoricalRateService`, and `ForecastingService` directly. Zero regression, scaling, API calling, or metric logic should ever exist inside `app.py` or `agent-skill/`.
2. **Terminology Accuracy:** All UI captions and Agent Skill outputs must clearly state that Frankfurter supplies **official daily ECB reference rates** (published ~16:00 CET on ECB bank business days), **never** real-time executable Forex trading quotes.
3. **Clean Separation in `src/ml/`:** Keep `BaseForecaster` uniform across baselines and return-space regressions; isolate target transforms (`price -> log-return -> price`) inside a clean wrapper/feature-target adapter rather than tangling data acquisition (`src/api/`) with ML math.
4. **Decoupled Package Exports:** Maintain PEP 562 lazy package exports in `src/core/__init__.py` (established in Phase 2I-S) so `src.ml` can consume domain data classes (`HistoricalRateSeries`) from `src.core.history` while `src.core.forecasting` orchestrates `src.ml.*` cleanly.

---

## 9. Prioritized Implementation Roadmap *(Proposed Only — Do Not Execute Yet)*

| Priority | Proposed Phase | Scope & Rationale |
| :---: | :--- | :--- |
| **P0** | **Phase 2K Experiment (Validation Prototype)** | Execute the proposed comparative experiment (`experiments/phase_2j_experiment_proposal.md`) verifying new statistical baselines + stationary return-space Ridge/cross-pair models against `PersistenceForecaster` cleanly on untouched final test data before modifying production `ForecastingService`. |
| **P1** | **Targeted ML Enhancement (Conditional on Phase 2K Results)** | Only promote baselines/models into `src/ml/` (`models.py`, `features.py`, `regression.py`) that meet Phase 2K's practical & statistical success criteria; add minimum fold warmup guard (`min_train_size >= 60` default for 20d features or keep regression gated until enough observations exist). |
| **P1** | **Backend Wiring into `app.py` & Agent Skill** | Refactor `app.py` to consume `src/core/{converter,history,forecasting}` and implement `agent-skill/currency-intelligence-agent` thin wrappers calling the exact same backend services (never duplicating logic). |
| **P2** | **Optional Significance & Regime Telemetry** | Add optional `Diebold-Mariano` / `Clark-West` summary diagnostics and fold-count stability checks inside `src/ml/evaluation.py` / `ForecastResult`. |
| **P3** | **External Central-Bank Context Exploration** | Only if P0–P1 justify further complexity, evaluate open BIS/ECB SDMX policy-rate differentials with strict publication-timestamp alignment and zero FRED ML-licensing exposure. |

---

## 10. Open Questions for Review

1. Should `ForecastingService`'s default `min_train_size` remain `10` for short user queries (where regressions fall back or suffer variance), or should regression models automatically require a higher warmup threshold (e.g., `>= 30`–`60` observations) while baselines remain eligible on short windows?
2. Should Phase 2K's experiment retain the exact `2023-01-02 .. latest` date span (`999+` days) for direct comparability with Phase 2G and 2I, or expand backward (e.g., `2018-01-01 .. latest`) to gain higher statistical power across multiple interest-rate regimes while reserving the latest `15%` untouched?
3. If return-space regression fails to clear the practical improvement threshold (`>= 2%` MAE + non-negative RMSE over `Persistence`), should the Currency Intelligence Agent deliberately position `PersistenceForecaster` + honest volatility/historical context as the authoritative production default rather than forcing complex ML models?

---

## 11. References

### Project Sources Inspected
- `src/api/frankfurter.py`, `src/core/history.py`, `src/core/forecasting.py`, `src/core/__init__.py`
- `src/ml/dataset.py`, `src/ml/models.py`, `src/ml/features.py`, `src/ml/regression.py`, `src/ml/evaluation.py`, `src/ml/walk_forward.py`, `src/ml/__init__.py`
- `app.py`, `agent-skill/currency-intelligence-agent/SKILL.md`
- `docs/walk_forward_validation.md`, `docs/forecasting_service.md`
- `experiments/phase_2g_report.md`, `experiments/phase_2i_report.md`, `experiments/phase_2i_results.json`, `experiments/phase_2i_model_comparison.csv`

### External Literature & Official Provider Documentation `[External Research]`
1. Meese, R. A., & Rogoff, K. (1983). *Empirical exchange rate models of the seventies: Do they fit out of sample?* Journal of International Economics, 14(1–2), 3–24.
2. Diebold, F. X., & Mariano, R. S. (1995). *Comparing predictive accuracy.* Journal of Business & Economic Statistics, 13(3), 253–263.
3. Clark, T. E., & West, K. D. (2007). *Approximately normal tests for equal predictive accuracy in nested models.* Journal of Econometrics, 138(1), 291–311.
4. Engel, C., Mark, N. C., & West, K. D. (2008). *Exchange Rate Models Are Not as Bad as You Think.* NBER Macroeconomics Annual 2007, Vol. 22, University of Chicago Press (NBER Working Paper No. 13318).
5. Molodtsova, T., & Papell, D. H. (2009). *Out-of-sample exchange rate predictability with Taylor rule fundamentals.* Journal of International Economics, 77(2), 167–180.
6. Chen, Y.-C., Rogoff, K. S., & Rossi, B. (2010). *Can Exchange Rates Forecast Commodity Prices?* The Quarterly Journal of Economics, 125(3), 1145–1194.
7. Rossi, B. (2013). *Exchange Rate Predictability.* Journal of Economic Literature, 51(4), 1063–1119.
8. Frankfurter API Documentation & Source (`https://frankfurter.dev/`, `https://github.com/lineofflight/frankfurter`, MIT License).
9. European Central Bank (ECB) Data Portal SDMX 2.1 REST API (`https://data-api.ecb.europa.eu/service`, daily `EXR` reference rates published ~16:00 CET on working days).
10. Federal Reserve Statistical Release H.10 (*Foreign Exchange Rates*, weekly Monday 4:15 p.m. ET release schedule) & St. Louis Fed FRED / ALFRED Services Terms of Use (explicitly prohibiting AI/ML training via FRED API) and ALFRED point-in-time vintage data architecture.
11. Bank for International Settlements (BIS) SDMX REST API (v1.4.0 open research endpoints for central bank policy rates and NEER/REER effective exchange rates).
