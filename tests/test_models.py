"""Unit tests for baseline time-series forecasting models (Phase 2B)."""

from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Any

import pytest

from src.ml.dataset import InsufficientDataError, TimeSeriesDataset
from src.ml.models import (
    BaseForecaster,
    InvalidHorizonError,
    MeanForecaster,
    ModelError,
    ModelNotFittedError,
    PersistenceForecaster,
)

# ---------------------------------------------------------------------------
# Test Fixtures & Helpers
# ---------------------------------------------------------------------------


def make_dataset(
    rates: tuple[float, ...],
    start_date: date = date(2026, 3, 1),
    source: str = "EUR",
    target: str = "USD",
) -> TimeSeriesDataset:
    """Create a valid TimeSeriesDataset with given rates for deterministic testing."""
    dates = tuple(start_date + timedelta(days=i) for i in range(len(rates)))
    return TimeSeriesDataset(
        dates=dates,
        rates=rates,
        source_currency=source,
        target_currency=target,
    )


# ---------------------------------------------------------------------------
# 1. PersistenceForecaster Tests
# ---------------------------------------------------------------------------


def test_persistence_forecaster_single_step() -> None:
    """Verify single-step persistence prediction using the latest observation."""
    model = PersistenceForecaster()
    assert model.name == "PersistenceForecaster"
    assert model.is_fitted is False
    assert model.last_rate is None

    rates = (80.0, 81.5, 82.2)
    dataset = make_dataset(rates)
    fitted_model = model.fit(dataset)

    assert fitted_model is model
    assert model.is_fitted is True
    assert model.last_rate == 82.2

    forecast = model.predict(horizon=1)
    assert forecast == (82.2,)


def test_persistence_forecaster_multi_step() -> None:
    """Verify multi-step persistence recursively carries forward the latest observation."""
    model = PersistenceForecaster()
    model.fit([1.0850, 1.0875, 1.0920])

    forecast = model.predict(horizon=4)
    assert forecast == (1.0920, 1.0920, 1.0920, 1.0920)
    assert len(forecast) == 4


def test_persistence_forecaster_unfitted_raises() -> None:
    """Calling predict on an unfitted PersistenceForecaster must raise ModelNotFittedError."""
    model = PersistenceForecaster()
    with pytest.raises(ModelNotFittedError, match="not been fitted"):
        model.predict(horizon=1)


# ---------------------------------------------------------------------------
# 2. MeanForecaster Tests
# ---------------------------------------------------------------------------


def test_mean_forecaster_single_step() -> None:
    """Verify single-step mean prediction using the arithmetic mean of training rates."""
    model = MeanForecaster()
    assert model.name == "MeanForecaster"
    assert model.is_fitted is False
    assert model.mean_rate is None

    rates = (80.0, 82.0, 84.0)
    dataset = make_dataset(rates)
    fitted_model = model.fit(dataset)

    assert fitted_model is model
    assert model.is_fitted is True
    assert model.mean_rate == pytest.approx(82.0)

    forecast = model.predict(horizon=1)
    assert forecast == pytest.approx((82.0,))


def test_mean_forecaster_multi_step() -> None:
    """Verify multi-step mean prediction propagates the mean across all forecast steps."""
    model = MeanForecaster()
    model.fit([10.0, 20.0, 30.0, 40.0])  # Mean = 25.0

    forecast = model.predict(horizon=3)
    assert forecast == pytest.approx((25.0, 25.0, 25.0))
    assert len(forecast) == 3


def test_mean_forecaster_unfitted_raises() -> None:
    """Calling predict on an unfitted MeanForecaster must raise ModelNotFittedError."""
    model = MeanForecaster()
    with pytest.raises(ModelNotFittedError, match="not been fitted"):
        model.predict(horizon=1)


# ---------------------------------------------------------------------------
# 3. Model Interface & Subclassing Contract
# ---------------------------------------------------------------------------


def test_base_forecaster_inheritance() -> None:
    """Verify concrete forecasters implement BaseForecaster abstract methods."""
    assert issubclass(PersistenceForecaster, BaseForecaster)
    assert issubclass(MeanForecaster, BaseForecaster)
    assert issubclass(ModelNotFittedError, (ModelError, RuntimeError))
    assert issubclass(InvalidHorizonError, (ModelError, ValueError))


# ---------------------------------------------------------------------------
# 4. Invalid Horizon Handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("invalid_horizon", [0, -1, -10, 1.5, True, False, "1", None, [1]])
def test_invalid_horizon_rejected(invalid_horizon: Any) -> None:
    """Both models must reject non-positive or non-integer forecast horizons."""
    p_model = PersistenceForecaster().fit([85.0, 86.0])
    m_model = MeanForecaster().fit([85.0, 86.0])

    with pytest.raises(InvalidHorizonError):
        p_model.predict(horizon=invalid_horizon)

    with pytest.raises(InvalidHorizonError):
        m_model.predict(horizon=invalid_horizon)


# ---------------------------------------------------------------------------
# 5. Empty Training Data & Invalid Rate Handling
# ---------------------------------------------------------------------------


def test_empty_training_data_rejected() -> None:
    """Fitting on empty sequences or datasets must raise InsufficientDataError."""
    p_model = PersistenceForecaster()
    m_model = MeanForecaster()

    with pytest.raises(InsufficientDataError, match="cannot be empty"):
        p_model.fit([])

    with pytest.raises(InsufficientDataError, match="cannot be empty"):
        m_model.fit(())

    empty_dataset = TimeSeriesDataset(dates=(), rates=(), source_currency="EUR", target_currency="USD")
    with pytest.raises(InsufficientDataError, match="cannot be empty"):
        p_model.fit(empty_dataset)

    with pytest.raises(InsufficientDataError, match="cannot be empty"):
        m_model.fit(empty_dataset)


@pytest.mark.parametrize("invalid_rate", [0.0, -1.5, math.nan, math.inf, -math.inf])
def test_invalid_numeric_rates_rejected_during_fit(invalid_rate: float) -> None:
    """Fitting on non-positive or non-finite rates must raise ValueError."""
    p_model = PersistenceForecaster()
    m_model = MeanForecaster()

    with pytest.raises(ValueError, match="finite and strictly positive"):
        p_model.fit([85.0, invalid_rate])

    with pytest.raises(ValueError, match="finite and strictly positive"):
        m_model.fit([85.0, invalid_rate])


@pytest.mark.parametrize("invalid_type_rate", [True, False, "85.0", None, [85.0]])
def test_non_numeric_rates_rejected_during_fit(invalid_type_rate: Any) -> None:
    """Fitting on non-numeric or boolean elements must raise TypeError."""
    p_model = PersistenceForecaster()
    m_model = MeanForecaster()

    with pytest.raises(TypeError, match="must be a numeric float or int"):
        p_model.fit([85.0, invalid_type_rate])

    with pytest.raises(TypeError, match="must be a numeric float or int"):
        m_model.fit([85.0, invalid_type_rate])


@pytest.mark.parametrize("invalid_input", [123, 45.6, "rates", None, {"rates": [85.0]}])
def test_invalid_dataset_container_rejected(invalid_input: Any) -> None:
    """Fitting on unsupported containers must raise TypeError."""
    p_model = PersistenceForecaster()
    with pytest.raises(TypeError, match="Expected TimeSeriesDataset or sequence"):
        p_model.fit(invalid_input)
