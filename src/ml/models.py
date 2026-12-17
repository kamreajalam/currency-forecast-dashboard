"""Baseline Time-Series Forecasting Models.

Provides foundational baseline forecasting models (PersistenceForecaster and MeanForecaster)
for currency exchange rate time-series.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, Self

from src.ml.dataset import InsufficientDataError, TimeSeriesDataset

# ---------------------------------------------------------------------------
# Custom Exceptions Hierarchy
# ---------------------------------------------------------------------------


class ModelError(Exception):
    """Base exception for all forecasting model errors."""


class ModelNotFittedError(ModelError, RuntimeError):
    """Raised when predict() is called before the model has been fitted."""


class InvalidHorizonError(ModelError, ValueError):
    """Raised when forecast horizon is not a positive integer >= 1."""


# ---------------------------------------------------------------------------
# Input Validation Helpers
# ---------------------------------------------------------------------------


def _extract_and_validate_rates(
    data: TimeSeriesDataset | Sequence[float],
) -> tuple[float, ...]:
    """Extract and validate exchange rates from a TimeSeriesDataset or sequence.

    Args:
        data: TimeSeriesDataset or sequence of numeric rates.

    Returns:
        Tuple of validated finite, strictly positive float rates.

    Raises:
        TypeError: If data is neither a TimeSeriesDataset nor a sequence of numbers,
            or contains non-numeric / boolean values.
        InsufficientDataError: If data is empty.
        ValueError: If rates contain non-finite (NaN, inf) or non-positive values.
    """
    if isinstance(data, TimeSeriesDataset):
        raw_rates = data.rates
    elif isinstance(data, (list, tuple)) and not isinstance(data, (str, bytes)):
        raw_rates = data
    else:
        raise TypeError(
            f"Expected TimeSeriesDataset or sequence of numeric rates, got {type(data).__name__}."
        )

    if len(raw_rates) == 0:
        raise InsufficientDataError("Training data cannot be empty.")

    validated: list[float] = []
    for idx, rate in enumerate(raw_rates):
        if isinstance(rate, bool) or not isinstance(rate, (int, float)):
            raise TypeError(
                f"Rate at index {idx} must be a numeric float or int, got {type(rate).__name__}."
            )
        val = float(rate)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(
                f"Rate at index {idx} must be finite and strictly positive, got {rate}."
            )
        validated.append(val)

    return tuple(validated)


def _validate_horizon(horizon: Any) -> int:
    """Validate that forecast horizon is a positive integer >= 1.

    Args:
        horizon: Requested forecast horizon.

    Returns:
        Validated integer horizon.

    Raises:
        InvalidHorizonError: If horizon is a boolean, non-integer, or < 1.
    """
    if isinstance(horizon, bool) or not isinstance(horizon, int):
        raise InvalidHorizonError(
            f"Forecast horizon must be an integer, got {type(horizon).__name__}."
        )
    if horizon < 1:
        raise InvalidHorizonError(
            f"Forecast horizon must be a positive integer >= 1, got {horizon}."
        )
    return horizon


# ---------------------------------------------------------------------------
# Abstract Base Forecaster
# ---------------------------------------------------------------------------


class BaseForecaster(ABC):
    """Abstract base class establishing the forecasting model contract."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the descriptive model name."""

    @property
    @abstractmethod
    def is_fitted(self) -> bool:
        """Return True if model parameters have been estimated from training data."""

    @abstractmethod
    def fit(self, dataset: TimeSeriesDataset | Sequence[float]) -> Self:
        """Fit the model to training observations.

        Args:
            dataset: Training TimeSeriesDataset or sequence of rates.

        Returns:
            The fitted model instance (self).
        """

    @abstractmethod
    def predict(self, horizon: int = 1) -> tuple[float, ...]:
        """Generate forecasts for the specified forward horizon.

        Args:
            horizon: Number of future time steps to predict (default: 1).

        Returns:
            Tuple of predicted exchange rates of length equal to horizon.
        """


# ---------------------------------------------------------------------------
# Concrete Baseline Models
# ---------------------------------------------------------------------------


class PersistenceForecaster(BaseForecaster):
    """Naive persistence baseline forecaster (Random Walk / Last-Known-Value).

    Predicts the next observation using the latest available training rate:
        y_{T+1} = y_T

    For multi-step horizons, the latest observation is recursively carried forward:
        y_{T+k} = y_T, for all k in [1, horizon].
    """

    def __init__(self) -> None:
        """Initialize unfitted PersistenceForecaster."""
        self._last_rate: float | None = None
        self._is_fitted: bool = False

    @property
    def name(self) -> str:
        """Return model identifier."""
        return "PersistenceForecaster"

    @property
    def is_fitted(self) -> bool:
        """Return fitting status."""
        return self._is_fitted

    @property
    def last_rate(self) -> float | None:
        """Return the last observed training rate, or None if unfitted."""
        return self._last_rate

    def fit(self, dataset: TimeSeriesDataset | Sequence[float]) -> Self:
        """Fit model using only the latest observation in the training dataset.

        Args:
            dataset: Training TimeSeriesDataset or sequence of numeric rates.

        Returns:
            Fitted PersistenceForecaster instance (self).

        Raises:
            TypeError: If dataset has an unsupported type or contains non-numeric data.
            InsufficientDataError: If dataset contains zero observations.
            ValueError: If rates contain non-finite or non-positive values.
        """
        rates = _extract_and_validate_rates(dataset)
        self._last_rate = rates[-1]
        self._is_fitted = True
        return self

    def predict(self, horizon: int = 1) -> tuple[float, ...]:
        """Predict the next observation(s) carrying forward the last training rate.

        Args:
            horizon: Number of future steps to forecast (default: 1).

        Returns:
            Tuple of predicted rates of length equal to horizon.

        Raises:
            ModelNotFittedError: If predict is called before fit().
            InvalidHorizonError: If horizon is not a positive integer >= 1.
        """
        if not self._is_fitted or self._last_rate is None:
            raise ModelNotFittedError(
                "PersistenceForecaster has not been fitted. Call fit() with training data first."
            )

        valid_horizon = _validate_horizon(horizon)
        return tuple(self._last_rate for _ in range(valid_horizon))


class MeanForecaster(BaseForecaster):
    """Arithmetic mean baseline forecaster.

    Predicts future observations using the sample mean of historical training rates:
        y_{T+k} = (1 / T) * sum_{t=1}^T y_t, for all k in [1, horizon].
    """

    def __init__(self) -> None:
        """Initialize unfitted MeanForecaster."""
        self._mean_rate: float | None = None
        self._is_fitted: bool = False

    @property
    def name(self) -> str:
        """Return model identifier."""
        return "MeanForecaster"

    @property
    def is_fitted(self) -> bool:
        """Return fitting status."""
        return self._is_fitted

    @property
    def mean_rate(self) -> float | None:
        """Return the calculated training mean rate, or None if unfitted."""
        return self._mean_rate

    def fit(self, dataset: TimeSeriesDataset | Sequence[float]) -> Self:
        """Fit model by calculating the arithmetic mean of training observations.

        Args:
            dataset: Training TimeSeriesDataset or sequence of numeric rates.

        Returns:
            Fitted MeanForecaster instance (self).

        Raises:
            TypeError: If dataset has an unsupported type or contains non-numeric data.
            InsufficientDataError: If dataset contains zero observations.
            ValueError: If rates contain non-finite or non-positive values.
        """
        rates = _extract_and_validate_rates(dataset)
        self._mean_rate = float(sum(rates) / len(rates))
        self._is_fitted = True
        return self

    def predict(self, horizon: int = 1) -> tuple[float, ...]:
        """Predict future observations using the historical training mean.

        Args:
            horizon: Number of future steps to forecast (default: 1).

        Returns:
            Tuple of predicted rates of length equal to horizon.

        Raises:
            ModelNotFittedError: If predict is called before fit().
            InvalidHorizonError: If horizon is not a positive integer >= 1.
        """
        if not self._is_fitted or self._mean_rate is None:
            raise ModelNotFittedError(
                "MeanForecaster has not been fitted. Call fit() with training data first."
            )

        valid_horizon = _validate_horizon(horizon)
        return tuple(self._mean_rate for _ in range(valid_horizon))
