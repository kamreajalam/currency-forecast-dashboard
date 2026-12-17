# Chronological Walk-Forward Validation Framework

## Overview

Walk-forward validation (also known as rolling or expanding-window backtesting) is the gold standard for evaluating time-series forecasting models in financial and economic domains.

Standard cross-validation techniques (such as $k$-fold cross-validation with random shuffling) destroy sequential temporal structure and introduce **lookahead bias**—training models on future information to predict past observations. In contrast, chronological walk-forward validation strictly mirrors genuine real-world forecasting: at every point in time, a model is trained exclusively on observations available prior to that date, produces an out-of-sample forecast for an unseen future horizon, and evaluates against ground truth as time advances.

> **Important Domain Context:**  
> All exchange rates in this system represent **daily reference rates** published by the European Central Bank (ECB) at approximately 16:00 CET on working business days. These evaluation metrics measure the statistical fidelity of time-series reference-rate projections; they are **not** live financial trading signals or execution predictions.

---

## Expanding Training Windows

In this framework, training windows expand chronologically as the forecast origin advances:

```
Fold 0: [=== Training Window: t_0 to t_9 ===] -> Predict: t_10 (Target)
Fold 1: [==== Training Window: t_0 to t_10 ===] -> Predict: t_11 (Target)
Fold 2: [===== Training Window: t_0 to t_11 ===] -> Predict: t_12 (Target)
Fold 3: [====== Training Window: t_0 to t_12 ===] -> Predict: t_13 (Target)
```

1. **Monotonic Expansion:** The initial training set contains at least `min_train_size` sequential observations (default: 10).
2. **Step Size (`step_size`):** Controls the interval by which the forecast origin advances after each evaluation fold (default: 1).
3. **No Lookahead:** For fold $k$, the model parameters and feature preprocessing scalers have zero access to the target observation $t$ or any subsequent time step.

---

## Defining the Forecast Origin

The **forecast origin** ($T$) represents the exact temporal cutoff point separating the known historical training period from the unknown future validation period:

- **Training Period:** $[t_0, t_1, \dots, t_{T-1}]$
- **Training Start Date:** Calendar date of $t_0$.
- **Training End Date (Forecast Origin Date):** Calendar date of $t_{T-1}$.
- **Target Date:** Calendar date of $t_T$.
- **Forecast Horizon ($h$):** In Phase 2E, $h = 1$ (one-step-ahead forecasting: predicting $t_T$ from origin $t_{T-1}$).

---

## Why Next-Step Features Differ from the Final Training Feature Row

A subtle but critical architectural distinction exists when evaluating supervised regression models on time-series feature tables:

1. **The Final Training Feature Row:**
   - In a training `FeatureDataset`, every row $X_i$ is aligned with an observed target $y_i$.
   - The final training feature row $X_{\text{train}}[-1]$ was constructed from observations $(t_{T-4}, t_{T-3}, t_{T-2})$ to predict the in-sample target at $t_{T-1}$.
   - Evaluating on $X_{\text{train}}[-1]$ merely produces an in-sample re-prediction of the final training target, **not** the unobserved future observation.

2. **The Next-Step Feature Row (`build_next_step_features`):**
   - To predict the unseen out-of-sample target at $t_T$, the model requires the feature state available at forecast origin $t_{T-1}$.
   - For lookback $L = 3$, this vector is constructed from observations $(t_{T-3}, t_{T-2}, t_{T-1})$.
   - These observations are strictly historical relative to $t_T$, but represent the most up-to-date market state available at the origin.

```
Observations:    ...  [t_{T-3}]    [t_{T-2}]    [t_{T-1}]   |   [t_T]
                                                            |
Final Train Row:     (lag_3)      (lag_2)      (lag_1) -> predicts [t_{T-1}]
Next-Step Row:                    (lag_3)      (lag_2)   (lag_1) -> predicts [t_T] (Unseen)
```

---

## Evaluation Metrics Calculation

Out-of-sample performance across all $K$ walk-forward folds is summarized by two standard metrics:

### Mean Absolute Error (MAE)
$$\text{MAE} = \frac{1}{K} \sum_{k=1}^K |y_k - \hat{y}_k|$$
Measures average forecast deviation in original currency units.

### Root Mean Squared Error (RMSE)
$$\text{RMSE} = \sqrt{\frac{1}{K} \sum_{k=1}^K (y_k - \hat{y}_k)^2}$$
Penalizes larger forecast outliers more heavily due to quadratic error squaring prior to averaging.

---

## Limitations of Small Historical Datasets

1. **Underdetermined Supervised Regressors:** Supervised models with 7 feature columns require sufficient historical observations for stable coefficient estimation. With fewer than 10 training samples, ordinary least squares estimators have high variance.
2. **Short Backtesting Windows:** If the total observation history is very short, walk-forward validation yields only a small number of folds, increasing metric sensitivity to individual outlier trading sessions.
3. **Regime Shifts:** Expanding windows assume that historical relationships remain informative over time. Structural economic breaks or unexpected monetary policy shifts may cause older training data to dilute recent trend responsiveness.
