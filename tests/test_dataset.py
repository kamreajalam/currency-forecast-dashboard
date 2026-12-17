"""Unit tests for the TimeSeriesDataset and chronological splitting module."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import pytest

from src.core.history import HistoricalObservation, HistoricalRateSeries
from src.ml.dataset import (
    DatasetError,
    InsufficientDataError,
    InvalidSplitFractionError,
    TimeSeriesDataset,
    TrainTestSplit,
    prepare_time_series_dataset,
    split_time_series,
)

# ---------------------------------------------------------------------------
# Test Helpers
# ---------------------------------------------------------------------------


def make_test_series(
    count: int = 10,
    start_date: date = date(2026, 3, 1),
    base_rate: float = 85.0,
    step: float = 0.1,
    source: str = "USD",
    target: str = "INR",
) -> HistoricalRateSeries:
    """Helper to generate a valid HistoricalRateSeries for testing."""
    observations = tuple(
        HistoricalObservation(
            date=start_date + timedelta(days=i),
            rate=round(base_rate + (i * step), 4),
        )
        for i in range(count)
    )
    return HistoricalRateSeries(
        source_currency=source,
        target_currency=target,
        start_date=observations[0].date,
        end_date=observations[-1].date,
        observations=observations,
    )


# ---------------------------------------------------------------------------
# 1. Successful Dataset Preparation & Chronological Ordering
# ---------------------------------------------------------------------------


def test_successful_dataset_preparation() -> None:
    """Verify extracting valid TimeSeriesDataset from HistoricalRateSeries."""
    series = make_test_series(count=8)

    dataset = prepare_time_series_dataset(series, min_observations=5)

    assert isinstance(dataset, TimeSeriesDataset)
    assert len(dataset) == 8
    assert dataset.source_currency == "USD"
    assert dataset.target_currency == "INR"
    assert len(dataset.dates) == 8
    assert len(dataset.rates) == 8

    # Assert observation preservation
    assert dataset.dates[0] == date(2026, 3, 1)
    assert dataset.dates[-1] == date(2026, 3, 8)
    assert dataset.rates[0] == 85.0
    assert dataset.rates[1] == 85.1


def test_chronological_ordering_preserved() -> None:
    """Verify extracted dates and rates are strictly chronological."""
    series = make_test_series(count=12)
    dataset = prepare_time_series_dataset(series)

    for i in range(len(dataset) - 1):
        assert dataset.dates[i] < dataset.dates[i + 1]


def test_dataset_post_init_mismatch_raises_value_error() -> None:
    """Verify dataclass __post_init__ catches length mismatch between dates and rates."""
    with pytest.raises(ValueError, match="must match exactly"):
        TimeSeriesDataset(
            dates=(date(2026, 3, 1), date(2026, 3, 2)),
            rates=(85.0,),
            source_currency="USD",
            target_currency="INR",
        )


# ---------------------------------------------------------------------------
# 2. Validation & Edge Cases: Invalid Rates & Insufficient Data
# ---------------------------------------------------------------------------


def test_invalid_type_raises_type_error() -> None:
    """Verify passing a non-HistoricalRateSeries raises TypeError."""
    with pytest.raises(TypeError, match="Expected HistoricalRateSeries"):
        prepare_time_series_dataset("not_a_series")  # type: ignore[arg-type]


def test_insufficient_observations_rejected() -> None:
    """Verify series with fewer observations than threshold raises InsufficientDataError."""
    series = make_test_series(count=4)
    with pytest.raises(InsufficientDataError, match="Insufficient observations"):
        prepare_time_series_dataset(series, min_observations=5)


@pytest.mark.parametrize(
    "invalid_rate",
    [0.0, -1.0, float("nan"), float("inf"), float("-inf"), True, False, "85.0"],
)
def test_invalid_rates_rejected(invalid_rate: Any) -> None:
    """Verify non-positive, non-finite, boolean, and non-numeric rates are rejected."""
    observations = (
        HistoricalObservation(date=date(2026, 3, 1), rate=85.0),
        HistoricalObservation(date=date(2026, 3, 2), rate=85.1),
        HistoricalObservation(date=date(2026, 3, 3), rate=85.2),
        HistoricalObservation(date=date(2026, 3, 4), rate=85.3),
        HistoricalObservation(date=date(2026, 3, 5), rate=invalid_rate),
    )
    series = HistoricalRateSeries(
        source_currency="USD",
        target_currency="INR",
        start_date=date(2026, 3, 1),
        end_date=date(2026, 3, 5),
        observations=observations,
    )

    with pytest.raises(DatasetError, match="must be"):
        prepare_time_series_dataset(series, min_observations=5)


# ---------------------------------------------------------------------------
# 3. Chronological Train/Test Splitting & Leakage Prevention
# ---------------------------------------------------------------------------


def test_chronological_train_test_split() -> None:
    """Verify chronological split partitions data without shuffling."""
    series = make_test_series(count=10)
    dataset = prepare_time_series_dataset(series)

    # 10 observations with 20% test fraction -> 8 train, 2 test
    split = split_time_series(dataset, test_fraction=0.2)

    assert isinstance(split, TrainTestSplit)
    assert len(split.train) == 8
    assert len(split.test) == 2

    # Verify time ordering: training observations strictly precede test observations
    assert split.train.dates[-1] < split.test.dates[0]

    # Verify exact continuity: split point boundary
    assert split.train.dates[-1] == date(2026, 3, 8)
    assert split.test.dates[0] == date(2026, 3, 9)


def test_no_overlap_between_train_and_test() -> None:
    """Verify zero overlap between training and test sets (no leakage)."""
    series = make_test_series(count=15)
    dataset = prepare_time_series_dataset(series)

    split = split_time_series(dataset, test_fraction=0.33)

    train_dates_set = set(split.train.dates)
    test_dates_set = set(split.test.dates)

    # Sets must be completely disjoint
    assert train_dates_set.isdisjoint(test_dates_set)

    # Sum of partition sizes must equal total dataset size
    assert len(split.train) + len(split.test) == len(dataset)


# ---------------------------------------------------------------------------
# 4. Split Fraction Validation & Boundary Conditions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "invalid_fraction",
    [0.0, 1.0, -0.2, 1.5, float("nan"), float("inf"), True, False, "0.2", None],
)
def test_invalid_test_fractions_rejected(invalid_fraction: Any) -> None:
    """Verify fractions outside the open interval (0.0, 1.0) raise InvalidSplitFractionError."""
    dataset = prepare_time_series_dataset(make_test_series(count=10))

    with pytest.raises(InvalidSplitFractionError, match="test_fraction must be"):
        split_time_series(dataset, test_fraction=invalid_fraction)


def test_split_invalid_dataset_type_raises_type_error() -> None:
    """Verify passing non-TimeSeriesDataset to split raises TypeError."""
    with pytest.raises(TypeError, match="Expected TimeSeriesDataset"):
        split_time_series("not_a_dataset")  # type: ignore[arg-type]


def test_small_dataset_boundary_conditions() -> None:
    """Verify splitting fails gracefully when partition minimum constraints cannot be met."""
    dataset = prepare_time_series_dataset(make_test_series(count=5))

    # With dataset size 5, min_train_size=4 and min_test_size=2 requires 6 items
    with pytest.raises(InsufficientDataError, match="Cannot split dataset"):
        split_time_series(dataset, test_fraction=0.2, min_train_size=4, min_test_size=2)


def test_dependency_free_operation() -> None:
    """Verify dataset functions operate with pure standard library types."""
    series = make_test_series(count=6)
    dataset = prepare_time_series_dataset(series)
    split = split_time_series(dataset, test_fraction=0.33)

    assert isinstance(split.train.dates, tuple)
    assert isinstance(split.train.rates, tuple)
    assert all(isinstance(d, date) for d in split.train.dates)
    assert all(isinstance(r, float) for r in split.train.rates)
