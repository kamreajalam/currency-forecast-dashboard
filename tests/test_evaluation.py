"""Unit tests for time-series forecasting evaluation metrics and evaluation pipeline (Phase 2B)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date, timedelta
from typing import Any, Self

import pytest

from src.ml.dataset import TimeSeriesDataset, TrainTestSplit
from src.ml.evaluation import (
    EvaluationError,
    EvaluationResult,
    MetricError,
    evaluate_model,
    mean_absolute_error,
    root_mean_squared_error,
)
from src.ml.models import (
    BaseForecaster,
    MeanForecaster,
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


class SpyForecaster(BaseForecaster):
    """Spy forecaster used to strictly verify train/test isolation during evaluate_model."""

    def __init__(self) -> None:
        self.fitted_with: Any = None
        self._is_fitted: bool = False

    @property
    def name(self) -> str:
        return "SpyForecaster"

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    def fit(self, dataset: TimeSeriesDataset | Sequence[float]) -> Self:
        self.fitted_with = dataset
        self._is_fitted = True
        return self

    def predict(self, horizon: int = 1) -> tuple[float, ...]:
        return tuple(1.0 for _ in range(horizon))


def test_metric_exception_hierarchy() -> None:
    """Verify MetricError inherits from EvaluationError and ValueError."""
    assert issubclass(MetricError, (EvaluationError, ValueError))


# ---------------------------------------------------------------------------
# 1. MAE Metric Calculations
# ---------------------------------------------------------------------------


def test_mean_absolute_error_exact() -> None:
    """Verify MAE calculation on known deterministic inputs."""
    actual = [10.0, 20.0, 30.0]
    predicted = [12.0, 19.0, 33.0]
    # Errors: |10-12|=2, |20-19|=1, |30-33|=3 -> Sum = 6, Mean = 2.0
    mae = mean_absolute_error(actual, predicted)
    assert mae == pytest.approx(2.0)
    assert isinstance(mae, float)


def test_mean_absolute_error_zero() -> None:
    """MAE on identical sequences must evaluate to exactly 0.0."""
    actual = (1.085, 1.090, 1.095)
    predicted = (1.085, 1.090, 1.095)
    assert mean_absolute_error(actual, predicted) == 0.0


# ---------------------------------------------------------------------------
# 2. RMSE Metric Calculations
# ---------------------------------------------------------------------------


def test_root_mean_squared_error_exact() -> None:
    """Verify RMSE calculation on known deterministic inputs."""
    actual = [2.0, 4.0]
    predicted = [4.0, 1.0]
    # Squared errors: (2-4)^2=4, (4-1)^2=9 -> Sum = 13, Mean = 6.5 -> sqrt(6.5)
    rmse = root_mean_squared_error(actual, predicted)
    expected = math.sqrt(6.5)
    assert rmse == pytest.approx(expected)
    assert isinstance(rmse, float)


def test_root_mean_squared_error_zero() -> None:
    """RMSE on identical sequences must evaluate to exactly 0.0."""
    actual = [85.0, 85.5]
    predicted = [85.0, 85.5]
    assert root_mean_squared_error(actual, predicted) == 0.0


def test_rmse_penalizes_large_errors_more_than_mae() -> None:
    """Verify standard property: RMSE >= MAE, with equality only on uniform errors."""
    actual = [10.0, 10.0]
    predicted = [10.0, 14.0]  # Errors: 0 and 4
    mae = mean_absolute_error(actual, predicted)  # (0 + 4) / 2 = 2.0
    rmse = root_mean_squared_error(actual, predicted)  # sqrt((0 + 16) / 2) = sqrt(8) ≈ 2.8284
    assert mae == pytest.approx(2.0)
    assert rmse == pytest.approx(math.sqrt(8.0))
    assert rmse > mae


# ---------------------------------------------------------------------------
# 3. Invalid Metric Inputs
# ---------------------------------------------------------------------------


def test_metric_empty_inputs_rejected() -> None:
    """Empty actual or predicted sequences must raise MetricError."""
    with pytest.raises(MetricError, match="must not be empty"):
        mean_absolute_error([], [])

    with pytest.raises(MetricError, match="must not be empty"):
        root_mean_squared_error([], [])

    with pytest.raises(MetricError, match="must not be empty"):
        mean_absolute_error([1.0], [])

    with pytest.raises(MetricError, match="must not be empty"):
        root_mean_squared_error([], [1.0])


def test_metric_unequal_sequence_lengths_rejected() -> None:
    """Sequences with mismatched lengths must raise MetricError."""
    with pytest.raises(MetricError, match="Length mismatch"):
        mean_absolute_error([1.0, 2.0], [1.0])

    with pytest.raises(MetricError, match="Length mismatch"):
        root_mean_squared_error([1.0], [1.0, 2.0, 3.0])


@pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf])
def test_metric_non_finite_values_rejected(bad_val: float) -> None:
    """Sequences containing NaN or infinite values must raise MetricError."""
    with pytest.raises(MetricError, match="must be finite"):
        mean_absolute_error([1.0, bad_val], [1.0, 2.0])

    with pytest.raises(MetricError, match="must be finite"):
        root_mean_squared_error([1.0, 2.0], [bad_val, 2.0])


@pytest.mark.parametrize("bad_elem", [True, False, "1.0", None, [1.0]])
def test_metric_non_numeric_types_rejected(bad_elem: Any) -> None:
    """Sequences containing booleans or non-numeric types must raise TypeError."""
    with pytest.raises(TypeError, match="must be numeric"):
        mean_absolute_error([bad_elem], [1.0])

    with pytest.raises(TypeError, match="must be numeric"):
        root_mean_squared_error([1.0], [bad_elem])


def test_metric_non_sequence_types_rejected() -> None:
    """Non-sequence inputs must raise TypeError."""
    with pytest.raises(TypeError, match="must be sequences"):
        mean_absolute_error(1.0, 2.0)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 4. EvaluationResult Dataclass Invariants
# ---------------------------------------------------------------------------


def test_evaluation_result_properties_and_immutability() -> None:
    """EvaluationResult must be immutable and expose correct properties and aliases."""
    res = EvaluationResult(
        model_name="PersistenceForecaster",
        actual_values=(1.08, 1.09),
        predicted_values=(1.07, 1.07),
        mae=0.015,
        rmse=0.016,
    )

    assert res.model_name == "PersistenceForecaster"
    assert res.actual_values == (1.08, 1.09)
    assert res.predicted_values == (1.07, 1.07)
    assert res.actual == (1.08, 1.09)
    assert res.predicted == (1.07, 1.07)
    assert res.mae == 0.015
    assert res.rmse == 0.016

    # Verify frozen immutability
    with pytest.raises(AttributeError):
        res.mae = 0.02  # type: ignore[misc]


def test_evaluation_result_validation() -> None:
    """EvaluationResult validates model_name, length consistency, and non-negative metrics."""
    with pytest.raises(ValueError, match="non-empty string"):
        EvaluationResult(
            model_name="",
            actual_values=(1.0,),
            predicted_values=(1.0,),
            mae=0.0,
            rmse=0.0,
        )

    with pytest.raises(ValueError, match="must match"):
        EvaluationResult(
            model_name="TestModel",
            actual_values=(1.0, 2.0),
            predicted_values=(1.0,),
            mae=0.0,
            rmse=0.0,
        )

    with pytest.raises(ValueError, match="MAE must be a finite, non-negative"):
        EvaluationResult(
            model_name="TestModel",
            actual_values=(1.0,),
            predicted_values=(1.0,),
            mae=-0.5,
            rmse=0.0,
        )

    with pytest.raises(ValueError, match="RMSE must be a finite, non-negative"):
        EvaluationResult(
            model_name="TestModel",
            actual_values=(1.0,),
            predicted_values=(1.0,),
            mae=0.0,
            rmse=-0.5,
        )


# ---------------------------------------------------------------------------
# 5. Model Evaluation Pipeline (evaluate_model)
# ---------------------------------------------------------------------------


def test_evaluate_model_with_train_test_split() -> None:
    """Verify evaluate_model executing with TrainTestSplit container."""
    train_ds = make_dataset((10.0, 11.0, 12.0), start_date=date(2026, 3, 1))
    test_ds = make_dataset((12.5, 13.0), start_date=date(2026, 3, 4))
    split = TrainTestSplit(train=train_ds, test=test_ds)

    p_model = PersistenceForecaster()
    result = evaluate_model(p_model, split)

    assert result.model_name == "PersistenceForecaster"
    assert result.actual_values == (12.5, 13.0)
    # Persistence forecaster carries forward train[-1] = 12.0
    assert result.predicted_values == (12.0, 12.0)
    # Errors: |12.5 - 12.0| = 0.5, |13.0 - 12.0| = 1.0 -> MAE = 0.75
    assert result.mae == pytest.approx(0.75)
    # Squared: 0.25 + 1.0 = 1.25 -> RMSE = sqrt(0.625) ≈ 0.790569
    assert result.rmse == pytest.approx(math.sqrt(0.625))


def test_evaluate_model_with_mean_forecaster() -> None:
    """Verify evaluate_model executing MeanForecaster against test dataset."""
    train_ds = make_dataset((10.0, 20.0, 30.0))  # Mean = 20.0
    test_ds = make_dataset((22.0, 18.0), start_date=date(2026, 3, 4))
    split = TrainTestSplit(train=train_ds, test=test_ds)

    m_model = MeanForecaster()
    result = evaluate_model(m_model, split)

    assert result.model_name == "MeanForecaster"
    assert result.actual_values == (22.0, 18.0)
    assert result.predicted_values == pytest.approx((20.0, 20.0))
    # Errors: |22-20|=2, |18-20|=2 -> MAE = 2.0
    assert result.mae == pytest.approx(2.0)
    assert result.rmse == pytest.approx(2.0)


def test_evaluate_model_with_direct_datasets() -> None:
    """Verify evaluate_model accepts direct train and test TimeSeriesDataset arguments."""
    train_ds = make_dataset((80.0, 81.0, 82.0))
    test_ds = make_dataset((83.0,), start_date=date(2026, 3, 4))

    p_model = PersistenceForecaster()
    result = evaluate_model(p_model, train_ds, test=test_ds)

    assert result.model_name == "PersistenceForecaster"
    assert result.actual_values == (83.0,)
    assert result.predicted_values == (82.0,)
    assert result.mae == pytest.approx(1.0)
    assert result.rmse == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 6. Training / Test Data Isolation Guarantee
# ---------------------------------------------------------------------------


def test_training_test_isolation_guaranteed() -> None:
    """Prove conclusively that test observations are never passed to model.fit()."""
    train_ds = make_dataset((10.0, 11.0, 12.0), start_date=date(2026, 3, 1))
    test_ds = make_dataset((99.0, 100.0), start_date=date(2026, 3, 4))
    split = TrainTestSplit(train=train_ds, test=test_ds)

    spy = SpyForecaster()
    result = evaluate_model(spy, split)

    # Assert model.fit was called with train_ds, NOT test_ds and NOT split
    assert spy.fitted_with is train_ds
    assert spy.fitted_with is not test_ds
    assert result.actual_values == (99.0, 100.0)


def test_evaluate_model_empty_test_dataset_rejected() -> None:
    """Empty test partition must raise MetricError."""
    train_ds = make_dataset((10.0, 11.0, 12.0))
    empty_test_ds = TimeSeriesDataset(dates=(), rates=(), source_currency="EUR", target_currency="USD")
    split = TrainTestSplit(train=train_ds, test=empty_test_ds)

    p_model = PersistenceForecaster()
    with pytest.raises(MetricError, match="must contain at least one observation"):
        evaluate_model(p_model, split)


def test_evaluate_model_invalid_inputs_rejected() -> None:
    """evaluate_model must reject invalid model instances and malformed argument configurations."""
    train_ds = make_dataset((10.0, 11.0, 12.0))
    test_ds = make_dataset((13.0,))

    with pytest.raises(TypeError, match="Expected BaseForecaster"):
        evaluate_model("NotAModel", train_ds, test=test_ds)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Test dataset must be provided"):
        evaluate_model(PersistenceForecaster(), train_ds)

    with pytest.raises(TypeError, match="Expected test TimeSeriesDataset"):
        evaluate_model(PersistenceForecaster(), train_ds, test="NotADataset")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="Expected TrainTestSplit or TimeSeriesDataset"):
        evaluate_model(PersistenceForecaster(), "NotASplit")  # type: ignore[arg-type]
