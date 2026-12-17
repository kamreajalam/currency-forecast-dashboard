"""Time-Series Forecasting Evaluation Metrics and Evaluation Engine.

Provides standard regression metrics (MAE, RMSE), immutable evaluation results,
and a leakage-safe evaluation pipeline for currency forecasting models.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from src.ml.dataset import TimeSeriesDataset, TrainTestSplit
from src.ml.features import FeatureDataset
from src.ml.models import BaseForecaster

# ---------------------------------------------------------------------------
# Custom Exceptions Hierarchy
# ---------------------------------------------------------------------------


class EvaluationError(Exception):
    """Base exception for forecasting evaluation and metric errors."""


class MetricError(EvaluationError, ValueError):
    """Raised when metric inputs are empty, unequal in length, non-numeric, or non-finite."""


# ---------------------------------------------------------------------------
# Structured Result Dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvaluationResult:
    """Immutable structured container for model evaluation metrics and predictions."""

    model_name: str
    actual_values: tuple[float, ...]
    predicted_values: tuple[float, ...]
    mae: float
    rmse: float

    def __post_init__(self) -> None:
        """Validate result internal consistency upon creation."""
        if not self.model_name or not isinstance(self.model_name, str):
            raise ValueError("model_name must be a non-empty string.")

        if len(self.actual_values) != len(self.predicted_values):
            raise ValueError(
                f"Actual values count ({len(self.actual_values)}) and predicted values count "
                f"({len(self.predicted_values)}) must match."
            )

        if not math.isfinite(self.mae) or self.mae < 0.0:
            raise ValueError(f"MAE must be a finite, non-negative float, got {self.mae}.")

        if not math.isfinite(self.rmse) or self.rmse < 0.0:
            raise ValueError(f"RMSE must be a finite, non-negative float, got {self.rmse}.")

    @property
    def actual(self) -> tuple[float, ...]:
        """Convenience alias for actual_values."""
        return self.actual_values

    @property
    def predicted(self) -> tuple[float, ...]:
        """Convenience alias for predicted_values."""
        return self.predicted_values


# ---------------------------------------------------------------------------
# Metric Validation Helpers
# ---------------------------------------------------------------------------


def _validate_metric_sequences(
    actual: Sequence[float],
    predicted: Sequence[float],
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Validate and normalize actual and predicted sequence pairs for metric calculations.

    Args:
        actual: Sequence of observed ground-truth values.
        predicted: Sequence of forecasted values.

    Returns:
        Tuple of (validated_actual_floats, validated_predicted_floats).

    Raises:
        TypeError: If inputs are not sequences or contain boolean/non-numeric values.
        MetricError: If sequences are empty, have mismatched lengths, or contain NaN/inf.
    """
    if not isinstance(actual, (list, tuple)) or not isinstance(predicted, (list, tuple)):
        raise TypeError("Actual and predicted inputs must be sequences (list or tuple).")

    if len(actual) == 0 or len(predicted) == 0:
        raise MetricError("Actual and predicted sequences must not be empty.")

    if len(actual) != len(predicted):
        raise MetricError(
            f"Length mismatch: actual sequence has {len(actual)} elements, "
            f"predicted sequence has {len(predicted)} elements."
        )

    val_actual: list[float] = []
    for idx, y in enumerate(actual):
        if isinstance(y, bool) or not isinstance(y, (int, float)):
            raise TypeError(
                f"Actual value at index {idx} must be numeric, got {type(y).__name__}."
            )
        val_y = float(y)
        if not math.isfinite(val_y):
            raise MetricError(f"Actual value at index {idx} must be finite, got {y}.")
        val_actual.append(val_y)

    val_predicted: list[float] = []
    for idx, y_hat in enumerate(predicted):
        if isinstance(y_hat, bool) or not isinstance(y_hat, (int, float)):
            raise TypeError(
                f"Predicted value at index {idx} must be numeric, got {type(y_hat).__name__}."
            )
        val_y_hat = float(y_hat)
        if not math.isfinite(val_y_hat):
            raise MetricError(f"Predicted value at index {idx} must be finite, got {y_hat}.")
        val_predicted.append(val_y_hat)

    return tuple(val_actual), tuple(val_predicted)


# ---------------------------------------------------------------------------
# Evaluation Metrics
# ---------------------------------------------------------------------------


def mean_absolute_error(
    actual: Sequence[float],
    predicted: Sequence[float],
) -> float:
    """Compute the Mean Absolute Error (MAE) between actual and predicted sequences.

    MAE measures the average magnitude of the errors without considering their direction:
        MAE = (1 / N) * sum_{i=1}^N |y_i - y_hat_i|

    Args:
        actual: Ground-truth observations.
        predicted: Model predictions.

    Returns:
        Finite non-negative float representing the Mean Absolute Error.

    Raises:
        TypeError: If inputs are non-sequences or contain non-numeric types.
        MetricError: If inputs are empty, have unequal lengths, or contain NaN/inf.
    """
    act, pred = _validate_metric_sequences(actual, predicted)
    n = len(act)
    total_abs_error = sum(abs(a - p) for a, p in zip(act, pred, strict=True))
    return float(max(0.0, total_abs_error / n))


def root_mean_squared_error(
    actual: Sequence[float],
    predicted: Sequence[float],
) -> float:
    """Compute the Root Mean Squared Error (RMSE) between actual and predicted sequences.

    RMSE penalizes larger forecast deviations more heavily than MAE:
        RMSE = sqrt((1 / N) * sum_{i=1}^N (y_i - y_hat_i)^2)

    Args:
        actual: Ground-truth observations.
        predicted: Model predictions.

    Returns:
        Finite non-negative float representing the Root Mean Squared Error.

    Raises:
        TypeError: If inputs are non-sequences or contain non-numeric types.
        MetricError: If inputs are empty, have unequal lengths, or contain NaN/inf.
    """
    act, pred = _validate_metric_sequences(actual, predicted)
    n = len(act)
    total_squared_error = sum((a - p) ** 2 for a, p in zip(act, pred, strict=True))
    return float(max(0.0, math.sqrt(total_squared_error / n)))


# ---------------------------------------------------------------------------
# Leakage-Safe Model Evaluation Pipeline
# ---------------------------------------------------------------------------


def evaluate_regression_model(
    model: BaseForecaster,
    train_features: FeatureDataset,
    test_features: FeatureDataset,
) -> EvaluationResult:
    """Fit a regression forecaster on training features and evaluate on test features.

    Guarantees strict train/test isolation: the scaler and regression estimator
    are fitted exclusively on train_features.

    Args:
        model: BaseForecaster instance to fit and evaluate.
        train_features: FeatureDataset containing training features and targets.
        test_features: FeatureDataset containing test features and targets.

    Returns:
        Immutable EvaluationResult containing predictions, actual observations, MAE, and RMSE.

    Raises:
        TypeError: If inputs are not of expected types.
        MetricError: If test_features is empty.
    """
    if not isinstance(model, BaseForecaster):
        raise TypeError(f"Expected BaseForecaster, got {type(model).__name__}.")

    if not isinstance(train_features, FeatureDataset):
        raise TypeError(
            f"Expected train_features to be FeatureDataset, got {type(train_features).__name__}."
        )

    if not isinstance(test_features, FeatureDataset):
        raise TypeError(
            f"Expected test_features to be FeatureDataset, got {type(test_features).__name__}."
        )

    if len(test_features) == 0:
        raise MetricError("Test dataset must contain at least one observation.")

    # Strictly isolate test data: fit() receives ONLY train_features
    model.fit(train_features)

    # Predict using test feature rows
    predictions = model.predict(test_features)
    actuals = test_features.target_rates

    mae = mean_absolute_error(actuals, predictions)
    rmse = root_mean_squared_error(actuals, predictions)

    return EvaluationResult(
        model_name=model.name,
        actual_values=actuals,
        predicted_values=predictions,
        mae=mae,
        rmse=rmse,
    )


def evaluate_model(
    model: BaseForecaster,
    split: TrainTestSplit | TimeSeriesDataset | FeatureDataset,
    test: TimeSeriesDataset | FeatureDataset | None = None,
) -> EvaluationResult:
    """Fit a forecasting model using training data and evaluate against test observations.

    Guarantees strict train/test isolation: test data is never passed to model.fit().
    Supports both baseline time-series models (TimeSeriesDataset / TrainTestSplit)
    and supervised feature-based regression models (FeatureDataset).

    Args:
        model: BaseForecaster instance to fit and evaluate.
        split: TrainTestSplit, training TimeSeriesDataset, or training FeatureDataset.
        test: Test TimeSeriesDataset or FeatureDataset (required if split is not TrainTestSplit).

    Returns:
        Immutable EvaluationResult containing predictions, actual observations, MAE, and RMSE.

    Raises:
        TypeError: If model is not a BaseForecaster or dataset types are invalid.
        MetricError: If the test partition is empty.
    """
    if not isinstance(model, BaseForecaster):
        raise TypeError(f"Expected BaseForecaster, got {type(model).__name__}.")

    # Route FeatureDataset to regression evaluation pipeline
    if isinstance(split, FeatureDataset):
        if not isinstance(test, FeatureDataset):
            raise TypeError(
                f"When training features are provided as FeatureDataset, test must also be FeatureDataset, "
                f"got {type(test).__name__}."
            )
        return evaluate_regression_model(model, split, test)

    if isinstance(split, TrainTestSplit):
        train_data = split.train
        test_data = split.test
    elif isinstance(split, TimeSeriesDataset):
        if test is None:
            raise ValueError(
                "Test dataset must be provided when training dataset is passed directly."
            )
        if not isinstance(test, TimeSeriesDataset):
            raise TypeError(f"Expected test TimeSeriesDataset, got {type(test).__name__}.")
        train_data = split
        test_data = test
    else:
        raise TypeError(
            f"Expected TrainTestSplit or TimeSeriesDataset, got {type(split).__name__}."
        )

    if len(test_data) == 0:
        raise MetricError("Test dataset must contain at least one observation.")

    # Strictly isolate test observations: fit() receives ONLY train_data
    model.fit(train_data)

    # Forecast horizon corresponds exactly to the length of the test set
    horizon = len(test_data)
    predictions = model.predict(horizon=horizon)
    actuals = test_data.rates

    mae = mean_absolute_error(actuals, predictions)
    rmse = root_mean_squared_error(actuals, predictions)

    return EvaluationResult(
        model_name=model.name,
        actual_values=actuals,
        predicted_values=predictions,
        mae=mae,
        rmse=rmse,
    )
