"""Time-Series Forecasting Data Preparation Module.

Provides pure, framework-agnostic data structures and chronological partitioning
utilities for time-series exchange rate forecasting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Any

from src.core.history import HistoricalRateSeries

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MIN_OBSERVATIONS: int = 5
DEFAULT_MIN_TRAIN_SIZE: int = 3
DEFAULT_MIN_TEST_SIZE: int = 1


# ---------------------------------------------------------------------------
# Custom Exceptions Hierarchy
# ---------------------------------------------------------------------------


class DatasetError(Exception):
    """Base exception for time-series dataset preparation and splitting errors."""


class InsufficientDataError(DatasetError, ValueError):
    """Raised when observation count is insufficient for dataset creation or partitioning."""


class InvalidSplitFractionError(DatasetError, ValueError):
    """Raised when a test split fraction is outside the valid open interval (0.0, 1.0)."""


# ---------------------------------------------------------------------------
# Structured Data Objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TimeSeriesDataset:
    """Immutable container for clean, chronologically ordered Forex time-series observations."""

    dates: tuple[date, ...]
    rates: tuple[float, ...]
    source_currency: str
    target_currency: str

    def __post_init__(self) -> None:
        """Validate dataset internal consistency upon initialization."""
        if len(self.dates) != len(self.rates):
            raise ValueError(
                f"Dates count ({len(self.dates)}) and rates count ({len(self.rates)}) must match exactly."
            )

    def __len__(self) -> int:
        """Return the number of observations in the dataset."""
        return len(self.dates)


@dataclass(frozen=True)
class TrainTestSplit:
    """Immutable container for chronologically partitioned training and testing datasets."""

    train: TimeSeriesDataset
    test: TimeSeriesDataset


# ---------------------------------------------------------------------------
# Dataset Preparation & Partitioning Engine
# ---------------------------------------------------------------------------


def prepare_time_series_dataset(
    series: HistoricalRateSeries,
    min_observations: int = DEFAULT_MIN_OBSERVATIONS,
) -> TimeSeriesDataset:
    """Extract, validate, and prepare a TimeSeriesDataset from a HistoricalRateSeries.

    Args:
        series: HistoricalRateSeries containing historical Forex observations.
        min_observations: Minimum required observations threshold (default: 5).

    Returns:
        Immutable TimeSeriesDataset containing validated dates, rates, and currency metadata.

    Raises:
        TypeError: If series is not an instance of HistoricalRateSeries.
        InsufficientDataError: If the series has fewer observations than min_observations.
        DatasetError: If rates contain non-finite or non-positive values.
    """
    if not isinstance(series, HistoricalRateSeries):
        raise TypeError(f"Expected HistoricalRateSeries, got {type(series).__name__}.")

    obs_count = len(series)
    if obs_count < min_observations:
        raise InsufficientDataError(
            f"Insufficient observations for time-series dataset: required at least {min_observations}, "
            f"got {obs_count}."
        )

    # Extract dates and rates while validating integrity
    validated_dates = series.dates
    validated_rates: list[float] = []

    for idx, (obs_date, rate) in enumerate(zip(validated_dates, series.rates, strict=True)):
        if isinstance(rate, bool) or not isinstance(rate, (int, float)):
            raise DatasetError(
                f"Exchange rate at index {idx} ({obs_date.isoformat()}) must be numeric, got {type(rate).__name__}."
            )

        val = float(rate)
        if not math.isfinite(val) or val <= 0.0:
            raise DatasetError(
                f"Exchange rate at index {idx} ({obs_date.isoformat()}) must be finite and strictly positive, got {rate}."
            )
        validated_rates.append(val)

    # HistoricalRateSeries guarantees chronological sorting and uniqueness
    return TimeSeriesDataset(
        dates=validated_dates,
        rates=tuple(validated_rates),
        source_currency=series.source_currency,
        target_currency=series.target_currency,
    )


def split_time_series(
    dataset: TimeSeriesDataset,
    test_fraction: float = 0.2,
    min_train_size: int = DEFAULT_MIN_TRAIN_SIZE,
    min_test_size: int = DEFAULT_MIN_TEST_SIZE,
) -> TrainTestSplit:
    """Chronologically split a time-series dataset into non-overlapping training and test partitions.

    Guarantees strict time ordering: all training observations strictly precede all test observations.
    Random shuffling is avoided to prevent future-data lookahead leakage.

    Args:
        dataset: Prepared TimeSeriesDataset to partition.
        test_fraction: Proportion of observations allocated to the test set (0.0 < fraction < 1.0).
        min_train_size: Minimum required observations in the training set (default: 3).
        min_test_size: Minimum required observations in the test set (default: 1).

    Returns:
        TrainTestSplit containing train and test TimeSeriesDataset partitions.

    Raises:
        TypeError: If dataset is not a TimeSeriesDataset instance.
        InvalidSplitFractionError: If test_fraction is non-numeric, boolean, or not in (0.0, 1.0).
        InsufficientDataError: If the dataset cannot satisfy minimum train or test size constraints.
    """
    if not isinstance(dataset, TimeSeriesDataset):
        raise TypeError(f"Expected TimeSeriesDataset, got {type(dataset).__name__}.")

    validated_fraction = _validate_test_fraction(test_fraction)

    total_size = len(dataset)
    # Calculate test size using mathematical rounding
    test_size = round(total_size * validated_fraction)

    # Guard boundary conditions: test_size must be at least min_test_size
    test_size = max(test_size, min_test_size)

    train_size = total_size - test_size

    # Validate that both partitions satisfy minimum requirements
    if train_size < min_train_size:
        raise InsufficientDataError(
            f"Cannot split dataset of size {total_size}: training partition would have {train_size} observations, "
            f"fewer than required minimum of {min_train_size}."
        )

    if test_size < min_test_size:
        raise InsufficientDataError(
            f"Cannot split dataset of size {total_size}: test partition would have {test_size} observations, "
            f"fewer than required minimum of {min_test_size}."
        )

    # Chronological partition cutoff point
    split_idx = train_size

    train_dataset = TimeSeriesDataset(
        dates=dataset.dates[:split_idx],
        rates=dataset.rates[:split_idx],
        source_currency=dataset.source_currency,
        target_currency=dataset.target_currency,
    )

    test_dataset = TimeSeriesDataset(
        dates=dataset.dates[split_idx:],
        rates=dataset.rates[split_idx:],
        source_currency=dataset.source_currency,
        target_currency=dataset.target_currency,
    )

    return TrainTestSplit(train=train_dataset, test=test_dataset)


def _validate_test_fraction(fraction: Any) -> float:
    """Validate that test_fraction is a strictly positive, finite float in the open interval (0.0, 1.0)."""
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
        raise InvalidSplitFractionError(
            f"test_fraction must be a numeric value, got {type(fraction).__name__}."
        )

    val = float(fraction)
    if not math.isfinite(val) or val <= 0.0 or val >= 1.0:
        raise InvalidSplitFractionError(
            f"test_fraction must be strictly between 0.0 and 1.0 (exclusive), got {fraction}."
        )

    return val
