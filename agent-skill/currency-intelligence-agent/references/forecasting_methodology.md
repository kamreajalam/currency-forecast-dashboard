# Forecasting Methodology & Production Default Rationale

This document summarizes the forecasting architecture, evaluation discipline, and empirical findings (Phases 2G, 2I, and 2K) that govern the Currency Intelligence Agent CLI (`scripts/currency_cli.py`) and shared backend (`src.core.intelligence`).

---

## 1. Candidate Models Evaluated at Runtime

When executing `forecast`, the backend evaluates four models via expanding-window chronological walk-forward validation (`src.ml.walk_forward`) on identical out-of-sample target dates:

1. **`PersistenceForecaster`** (Production Default): Predicts the most recently observed rate at the forecast origin ($\hat{y}_{t+1} = y_t$).
2. **`MeanForecaster`**: Predicts the arithmetic mean of all observations strictly inside the training window.
3. **`LinearRegressionForecaster`**: Ordinary least squares trained on 7 causal lagged/rolling features (`lag_1`, `lag_2`, `lag_3`, `rolling_mean_3`, `rolling_std_3`, `rate_change`, `rate_pct_change`) with `StandardScaler` fit strictly inside each fold's training matrix.
4. **`RidgeRegressionForecaster`** ($\alpha = 1.0$): L2-regularized linear regression using the identical leakage-safe 7-feature matrix and fold-local `StandardScaler`.

---

## 2. Anti-Leakage & Evaluation Safeguards

- **Strict Chronological Windows:** Observations are ordered monotonically by ECB publication date and are never shuffled or interpolated across weekends/holidays.
- **Training-Only Feature Engineering & Scaling:** For every fold ending at forecast origin $t$, target $y_{t+1}$ and all future observations $> t$ are excluded before computing rolling features or fitting `StandardScaler`.
- **No Fake Future Dates:** Missing non-trading days are never fabricated, and next-observation predictions preserve `target_date = null` rather than blindly offsetting calendar dates.
- **Winner's-Curse Caveat:** Walk-forward MAE and RMSE reported alongside a run compare candidate accuracy across the requested window. They are useful for benchmarking, not an independent unbiased prediction confidence band for future outcomes.

---

## 3. Why `PersistenceForecaster` Remains the Production Default

Across three controlled empirical phases using real ECB daily reference rates (`2023-01-02` to `2026-11-27`, `999` observations each on **EUR/USD**, **USD/INR**, and **GBP/USD**), more complex baselines and regression models failed to justify replacing `PersistenceForecaster`:

### Phase 2G — Real-World Walk-Forward Comparison (`989` folds per pair)
- `LinearRegressionForecaster` and `RidgeRegressionForecaster` trailed `PersistenceForecaster` on all three pairs:
  - **MAE degradation:** `-1.45%` to `-4.38%` worse than Persistence.
  - **RMSE degradation:** `-2.29%` to `-7.16%` worse than Persistence.
- `MeanForecaster` severely lagged trending series (`-835.62%` to `-2153.41%` MAE).

### Phase 2I — Independent `70/15/15` Chronological Evaluation (`699` train / `150` validation / `150` untouched test)
- **EUR/USD:** Validation selected `PersistenceForecaster`, which remained best on untouched test (`MAE = 0.00269000`, `RMSE = 0.00355920`).
- **USD/INR:** Validation marginally preferred `RidgeRegressionForecaster` (`+0.31%` MAE), but on the untouched final test window Ridge overfit and degraded MAE by **`-3.12%`** and RMSE by **`-2.19%`**.
- **GBP/USD:** Validation-selected Ridge achieved `+0.96%` MAE gain on test (`0.00329149` vs `0.00332333`), while RMSE improvement was near zero (`+0.0005%`, `0.00440748` vs `0.00440750`).

### Phase 2K — Return-Space & G10 Cross-Pair Experiment (`23` candidates, `150` test obs)
- Reformulating targets to stationary daily log returns $r_t = \ln(P_t / P_{t-1})$ and adding lagged G10 cross-pair returns (`USD/JPY`, `EUR/CHF`, `EUR/GBP`, `USD/CAD`, `USD/AUD`) eliminated level-lag blowups (`MeanForecaster` errors) but yielded **zero pairs (`0/3`)** meeting the pre-committed acceptance criteria (`>= +2.0%` MAE and `>= +0.5%` RMSE improvement with Diebold–Mariano / Clark–West significance $p < 0.05$) on untouched final test data.
- Consistent with weak-form FX efficiency (Meese–Rogoff), `ZeroReturnPersistence` / `PersistenceForecaster` remains undefeated in production.

---

## 4. Operational Guidance for Agents

1. Run `forecast` without `--experimental-best` in normal operation so **`PersistenceForecaster`** governs `forecast_rate`.
2. Only pass `--experimental-best` when a user explicitly asks to inspect the in-window walk-forward MAE winner, and surface `benchmark_best_model` alongside `strategy_note` clearly.
3. Never represent `forecast_rate` as guaranteed future pricing or live tradable FX quotes.
4. Use `research --phase all` to cite verified benchmark metrics rather than quoting numbers from memory.
