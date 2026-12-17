"""Chronological Walk-Forward Validation Framework.

Provides expanding-window chronological validation to evaluate and compare
forecasting models (Persistence, Mean, Linear Regression, Ridge Regression)
on authentic out-of-sample trading observations without future lookahead leakage.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

from src.ml.dataset import InsufficientDataError, TimeSeriesDataset
from src.ml.evaluation import mean_absolute_error, root_mean_squared_error
from src.ml.features import (
    DEFAULT_LOOKBACK,
    InsufficientHistoryError,
    build_feature_dataset,
)
from src.ml.models import (
    BaseForecaster,
    MeanForecaster,
    PersistenceForecaster,
)
from src.ml.regression import (
    BaseRegressionForecaster,
    LinearRegressionForecaster,
    RidgeRegressionForecaster,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MIN_WALK_FORWARD_TRAIN_SIZE: int = 10
DEFAULT_STEP_SIZE: int = 1
DEFAULT_HORIZON: int = 1


# ---------------------------------------------------------------------------
# Structured Result Objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FoldResult:
    """Immutable evaluation result for a single walk-forward fold/step.

    Attributes:
        model_name: Name of the evaluated model.
        fold_index: 0-based sequential fold index.
        train_start_date: Calendar date of the first observation in the training set.
        train_end_date: Calendar date of the final observation in the training set (forecast origin).
        target_date: Calendar date of the target observation to predict.
        actual_rate: Ground-truth exchange rate observed on target_date.
        predicted_rate: Model forecast for target_date.
        absolute_error: Absolute difference |actual - predicted|.
        squared_error: Squared difference (actual - predicted)^2.
    """

    model_name: str
    fold_index: int
    train_start_date: date
    train_end_date: date
    target_date: date
    actual_rate: float
    predicted_rate: float
    absolute_error: float
    squared_error: float

    def __post_init__(self) -> None:
        """Validate fold result invariants."""
        if self.train_start_date > self.train_end_date:
            raise ValueError(
                f"train_start_date ({self.train_start_date}) cannot be after train_end_date ({self.train_end_date})."
            )
        if self.train_end_date >= self.target_date:
            raise ValueError(
                f"train_end_date ({self.train_end_date}) must strictly precede target_date ({self.target_date})."
            )
        if not math.isfinite(self.actual_rate) or self.actual_rate <= 0.0:
            raise ValueError(f"actual_rate must be finite and strictly positive, got {self.actual_rate}.")
        if not math.isfinite(self.predicted_rate):
            raise ValueError(f"predicted_rate must be finite, got {self.predicted_rate}.")
        if not math.isfinite(self.absolute_error) or self.absolute_error < 0.0:
            raise ValueError(f"absolute_error must be finite and non-negative, got {self.absolute_error}.")
        if not math.isfinite(self.squared_error) or self.squared_error < 0.0:
            raise ValueError(f"squared_error must be finite and non-negative, got {self.squared_error}.")

        expected_abs_err = abs(self.actual_rate - self.predicted_rate)
        if not math.isclose(self.absolute_error, expected_abs_err, rel_tol=1e-7, abs_tol=1e-7):
            raise ValueError(
                f"absolute_error ({self.absolute_error}) must match |actual - predicted| ({expected_abs_err})."
            )
        expected_sq_err = (self.actual_rate - self.predicted_rate) ** 2
        if not math.isclose(self.squared_error, expected_sq_err, rel_tol=1e-7, abs_tol=1e-7):
            raise ValueError(
                f"squared_error ({self.squared_error}) must match (actual - predicted)^2 ({expected_sq_err})."
            )


@dataclass(frozen=True)
class ModelWalkForwardResult:
    """Immutable aggregation of all walk-forward folds for a single model.

    Attributes:
        model_name: Name of the evaluated model.
        folds: Tuple of sequential FoldResult objects across all evaluation origins.
        mae: Mean Absolute Error aggregated across all evaluated folds.
        rmse: Root Mean Squared Error aggregated across all evaluated folds.
    """

    model_name: str
    folds: tuple[FoldResult, ...]
    mae: float
    rmse: float

    def __post_init__(self) -> None:
        """Validate aggregate metric consistency."""
        if not self.model_name or not isinstance(self.model_name, str):
            raise ValueError("model_name must be a non-empty string.")
        if len(self.folds) == 0:
            raise ValueError("ModelWalkForwardResult must contain at least one fold.")
        if not math.isfinite(self.mae) or self.mae < 0.0:
            raise ValueError(f"MAE must be finite and non-negative, got {self.mae}.")
        if not math.isfinite(self.rmse) or self.rmse < 0.0:
            raise ValueError(f"RMSE must be finite and non-negative, got {self.rmse}.")

    def __len__(self) -> int:
        """Return the number of evaluated folds."""
        return len(self.folds)

    @property
    def actual_rates(self) -> tuple[float, ...]:
        """Return tuple of all actual ground-truth rates."""
        return tuple(f.actual_rate for f in self.folds)

    @property
    def predicted_rates(self) -> tuple[float, ...]:
        """Return tuple of all predicted rates."""
        return tuple(f.predicted_rate for f in self.folds)

    @property
    def target_dates(self) -> tuple[date, ...]:
        """Return tuple of all forecast target dates."""
        return tuple(f.target_date for f in self.folds)


@dataclass(frozen=True)
class WalkForwardComparison:
    """Immutable multi-model benchmarking comparison over identical forecast origins.

    Attributes:
        model_results: Tuple of ModelWalkForwardResult instances for each evaluated model.
        target_dates: Common target dates evaluated across all models.
        actual_rates: Common actual ground-truth rates evaluated across all models.
    """

    model_results: tuple[ModelWalkForwardResult, ...]
    target_dates: tuple[date, ...]
    actual_rates: tuple[float, ...]

    def __post_init__(self) -> None:
        """Verify that all models were evaluated against identical ground truth."""
        if len(self.model_results) == 0:
            raise ValueError("WalkForwardComparison must contain at least one model result.")

        model_names = [res.model_name for res in self.model_results]
        if len(model_names) != len(set(model_names)):
            raise ValueError(
                f"Duplicate or ambiguous model names detected in comparison: {model_names}."
            )

        for res in self.model_results:
            if res.target_dates != self.target_dates:
                raise ValueError(
                    f"Model '{res.model_name}' target dates do not match common comparison target dates."
                )
            if res.actual_rates != self.actual_rates:
                raise ValueError(
                    f"Model '{res.model_name}' actual rates do not match common comparison actual rates."
                )

    @property
    def best_model_by_mae(self) -> str:
        """Return the model name achieving the lowest Mean Absolute Error."""
        return min(self.model_results, key=lambda r: r.mae).model_name

    @property
    def best_model_by_rmse(self) -> str:
        """Return the model name achieving the lowest Root Mean Squared Error."""
        return min(self.model_results, key=lambda r: r.rmse).model_name

    def get_result(self, model_name: str) -> ModelWalkForwardResult:
        """Retrieve evaluation result for a specific model name."""
        for res in self.model_results:
            if res.model_name == model_name:
                return res
        raise KeyError(f"Model '{model_name}' not found in comparison results.")

    def summary(self) -> tuple[dict[str, Any], ...]:
        """Return tabular summary dictionary for all models sorted by MAE."""
        sorted_results = sorted(self.model_results, key=lambda r: r.mae)
        return tuple(
            {
                "model_name": r.model_name,
                "mae": r.mae,
                "rmse": r.rmse,
                "folds_count": len(r),
            }
            for r in sorted_results
        )


# ---------------------------------------------------------------------------
# Next-Step Feature Construction
# ---------------------------------------------------------------------------


def _compute_sample_stdev(values: tuple[float, ...]) -> float:
    """Compute sample standard deviation using Bessel's correction (ddof=1)."""
    n = len(values)
    if n < 2:
        return 0.0
    mean_val = sum(values) / n
    variance = sum((x - mean_val) ** 2 for x in values) / (n - 1)
    return float(math.sqrt(max(0.0, variance)))


def build_next_step_features(
    dataset: TimeSeriesDataset,
    lookback: int = DEFAULT_LOOKBACK,
) -> tuple[float, ...]:
    """Construct the feature vector representing the state at the forecast origin.

    Used to predict the immediate next observation after the training period.

    Important distinction:
        In a training FeatureDataset, the final feature row was formed from
        observations (t-4, t-3, t-2) to predict the in-sample target at t-1.
        In contrast, this function extracts observations (t-3, t-2, t-1) available
        at the current forecast origin to predict the true out-of-sample target at t.

    Args:
        dataset: TimeSeriesDataset containing historical observations up to origin.
        lookback: Number of historical observations required (default: 3).

    Returns:
        Feature row tuple matching FEATURE_NAMES:
        (lag_1, lag_2, lag_3, rolling_mean_3, rolling_std_3, rate_change, rate_pct_change).

    Raises:
        TypeError: If dataset is not a TimeSeriesDataset instance.
        InsufficientHistoryError: If dataset contains fewer than lookback observations.
    """
    if not isinstance(dataset, TimeSeriesDataset):
        raise TypeError(f"Expected TimeSeriesDataset, got {type(dataset).__name__}.")

    rates = dataset.rates
    if len(rates) < lookback:
        raise InsufficientHistoryError(
            f"Cannot build next-step features: dataset has {len(rates)} observations, "
            f"but at least {lookback} are required."
        )

    lag_1 = rates[-1]
    lag_2 = rates[-2]
    lag_3 = rates[-3]
    window_3 = (lag_3, lag_2, lag_1)

    rolling_mean_3 = sum(window_3) / 3.0
    rolling_std_3 = _compute_sample_stdev(window_3)

    rate_change = lag_1 - lag_2
    rate_pct_change = (rate_change / lag_2) * 100.0

    return (
        lag_1,
        lag_2,
        lag_3,
        rolling_mean_3,
        rolling_std_3,
        rate_change,
        rate_pct_change,
    )


# ---------------------------------------------------------------------------
# Walk-Forward Validation Engine
# ---------------------------------------------------------------------------


def walk_forward_evaluate(
    model: BaseForecaster,
    dataset: TimeSeriesDataset,
    min_train_size: int = DEFAULT_MIN_WALK_FORWARD_TRAIN_SIZE,
    step_size: int = DEFAULT_STEP_SIZE,
    horizon: int = DEFAULT_HORIZON,
    lookback: int = DEFAULT_LOOKBACK,
) -> ModelWalkForwardResult:
    """Execute expanding-window walk-forward validation for a forecasting model.

    Guarantees:
        - Strict chronological order: never shuffles observations.
        - Leakage prevention: each fold fits model parameters and scaler strictly
          on observations preceding the forecast origin.
        - True out-of-sample next-step features: constructed from observations at origin.
        - Gaps preserved: missing trading days (weekends, holidays) are not fabricated.

    Args:
        model: Forecasting model to evaluate.
        dataset: Source TimeSeriesDataset containing sequential Forex observations.
        min_train_size: Minimum initial training window size (default: 10).
        step_size: Steps to advance the forecast origin per fold (default: 1).
        horizon: Forecast horizon (must be 1 for one-step validation).
        lookback: Feature lookback window (default: 3).

    Returns:
        Immutable ModelWalkForwardResult containing fold breakdowns, MAE, and RMSE.

    Raises:
        TypeError: If model is not a BaseForecaster or dataset is invalid.
        ValueError: If validation parameters are invalid or out of bounds.
        InsufficientDataError: If dataset contains insufficient observations for validation.
    """
    if not isinstance(model, BaseForecaster):
        raise TypeError(f"Expected BaseForecaster, got {type(model).__name__}.")

    if not isinstance(dataset, TimeSeriesDataset):
        raise TypeError(f"Expected TimeSeriesDataset, got {type(dataset).__name__}.")

    if isinstance(min_train_size, bool) or not isinstance(min_train_size, int) or min_train_size < (lookback + 1):
        raise ValueError(
            f"min_train_size must be an integer >= {lookback + 1} (lookback + 1), got {min_train_size!r}."
        )

    if isinstance(step_size, bool) or not isinstance(step_size, int) or step_size < 1:
        raise ValueError(f"step_size must be a positive integer >= 1, got {step_size!r}.")

    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon != 1:
        raise ValueError(f"Walk-forward validation currently supports 1-step-ahead forecasting (horizon=1), got {horizon!r}.")

    if isinstance(lookback, bool) or not isinstance(lookback, int) or lookback < 3:
        raise ValueError(f"lookback must be an integer >= 3, got {lookback!r}.")

    n_observations = len(dataset)
    min_required = min_train_size + 1
    if n_observations < min_required:
        raise InsufficientDataError(
            f"Dataset has {n_observations} observations, but walk-forward validation with "
            f"min_train_size={min_train_size} requires at least {min_required} observations."
        )

    folds: list[FoldResult] = []
    fold_idx = 0
    t = min_train_size

    while t < n_observations:
        # 1. Isolate historical observations available strictly prior to origin t
        train_sub = TimeSeriesDataset(
            dates=dataset.dates[:t],
            rates=dataset.rates[:t],
            source_currency=dataset.source_currency,
            target_currency=dataset.target_currency,
        )

        train_start = dataset.dates[0]
        train_end = dataset.dates[t - 1]
        target_date = dataset.dates[t]
        actual_rate = dataset.rates[t]

        # 2. Fit isolated model copy and predict target at origin t
        fold_model = copy.deepcopy(model)
        if isinstance(fold_model, BaseRegressionForecaster):
            # Fit feature scaler and regression estimator on training window
            train_features = build_feature_dataset(train_sub, lookback=lookback)
            fold_model.fit(train_features)

            # Construct genuine next-step feature row from observations up to origin t
            next_step_row = build_next_step_features(train_sub, lookback=lookback)
            pred = fold_model.predict([next_step_row])[0]
        else:
            # Baseline model: fit strictly on training series and forecast 1-step ahead
            fold_model.fit(train_sub)
            pred = fold_model.predict(horizon=1)[0]

        abs_err = abs(actual_rate - pred)
        sq_err = (actual_rate - pred) ** 2

        fold_res = FoldResult(
            model_name=model.name,
            fold_index=fold_idx,
            train_start_date=train_start,
            train_end_date=train_end,
            target_date=target_date,
            actual_rate=actual_rate,
            predicted_rate=pred,
            absolute_error=abs_err,
            squared_error=sq_err,
        )
        folds.append(fold_res)

        fold_idx += 1
        t += step_size

    actual_rates = tuple(f.actual_rate for f in folds)
    predicted_rates = tuple(f.predicted_rate for f in folds)
    agg_mae = mean_absolute_error(actual_rates, predicted_rates)
    agg_rmse = root_mean_squared_error(actual_rates, predicted_rates)

    return ModelWalkForwardResult(
        model_name=model.name,
        folds=tuple(folds),
        mae=agg_mae,
        rmse=agg_rmse,
    )


def compare_models_walk_forward(
    dataset: TimeSeriesDataset,
    models: Sequence[BaseForecaster] | None = None,
    min_train_size: int = DEFAULT_MIN_WALK_FORWARD_TRAIN_SIZE,
    step_size: int = DEFAULT_STEP_SIZE,
    horizon: int = DEFAULT_HORIZON,
    lookback: int = DEFAULT_LOOKBACK,
) -> WalkForwardComparison:
    """Benchmark and compare multiple forecasting models over identical walk-forward folds.

    Defaults to evaluating all four core models:
        1. PersistenceForecaster (naive baseline)
        2. MeanForecaster (historical average)
        3. LinearRegressionForecaster (OLS with scaled lag features)
        4. RidgeRegressionForecaster (L2 regularized with scaled lag features)

    Args:
        dataset: Source TimeSeriesDataset.
        models: Optional sequence of BaseForecaster instances to compare.
        min_train_size: Minimum initial training window (default: 10).
        step_size: Step size to advance forecast origin (default: 1).
        horizon: Forecast horizon (default: 1).
        lookback: Feature lookback window (default: 3).

    Returns:
        Immutable WalkForwardComparison container.

    Raises:
        ValueError: If models sequence is empty.
    """
    if models is None:
        models = (
            PersistenceForecaster(),
            MeanForecaster(),
            LinearRegressionForecaster(),
            RidgeRegressionForecaster(alpha=1.0),
        )

    if len(models) == 0:
        raise ValueError("models sequence must not be empty.")

    results: list[ModelWalkForwardResult] = []
    for m in models:
        res = walk_forward_evaluate(
            model=m,
            dataset=dataset,
            min_train_size=min_train_size,
            step_size=step_size,
            horizon=horizon,
            lookback=lookback,
        )
        results.append(res)

    common_target_dates = results[0].target_dates
    common_actual_rates = results[0].actual_rates

    return WalkForwardComparison(
        model_results=tuple(results),
        target_dates=common_target_dates,
        actual_rates=common_actual_rates,
    )
