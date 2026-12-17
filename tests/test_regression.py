"""Unit tests for supervised regression forecasting models and evaluation (Phase 2D)."""

from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Any

import numpy as np
import pytest

from src.ml.dataset import InsufficientDataError, TimeSeriesDataset, TrainTestSplit
from src.ml.evaluation import (
    EvaluationResult,
    MetricError,
    evaluate_model,
    evaluate_regression_model,
)
from src.ml.features import (
    FEATURE_NAMES,
    FeatureDataset,
)
from src.ml.models import (
    BaseForecaster,
    InvalidHorizonError,
    MeanForecaster,
    ModelNotFittedError,
    PersistenceForecaster,
)
from src.ml.regression import (
    BaseRegressionForecaster,
    LinearRegressionForecaster,
    RidgeRegressionForecaster,
)

# ---------------------------------------------------------------------------
# Test Helpers
# ---------------------------------------------------------------------------


def make_feature_dataset(
    n_samples: int = 10,
    n_features: int = len(FEATURE_NAMES),
    base_rate: float = 85.0,
    start_date: date = date(2026, 3, 1),
    source: str = "EUR",
    target: str = "USD",
) -> FeatureDataset:
    """Generate deterministic synthetic FeatureDataset for testing."""
    dates = tuple(start_date + timedelta(days=i) for i in range(n_samples))
    feature_rows = tuple(
        tuple(round(base_rate + (i * 0.1) + (j * 0.05), 4) for j in range(n_features))
        for i in range(n_samples)
    )
    target_rates = tuple(round(base_rate + (i * 0.1) + 0.5, 4) for i in range(n_samples))
    return FeatureDataset(
        dates=dates,
        feature_names=FEATURE_NAMES,
        feature_rows=feature_rows,
        target_rates=target_rates,
        source_currency=source,
        target_currency=target,
    )


# ---------------------------------------------------------------------------
# 1. LinearRegressionForecaster Tests
# ---------------------------------------------------------------------------


def test_linear_regression_training_and_one_step_prediction() -> None:
    """Verify LinearRegressionForecaster training and one-step predictions."""
    train_ds = make_feature_dataset(n_samples=15, base_rate=1.08)
    test_ds = make_feature_dataset(n_samples=5, base_rate=1.12, start_date=date(2026, 3, 20))

    model = LinearRegressionForecaster()
    assert model.name == "LinearRegressionForecaster"
    assert model.is_fitted is False
    assert model.scaler is None

    fitted_model = model.fit(train_ds)
    assert fitted_model is model
    assert model.is_fitted is True
    assert model.scaler is not None
    assert len(model.coef_) == len(FEATURE_NAMES)
    assert isinstance(model.intercept_, float)

    # Autonomous 1-step forecast from last training observation
    next_step = model.predict(horizon=1)
    assert len(next_step) == 1
    assert isinstance(next_step[0], float)
    assert math.isfinite(next_step[0])

    # Predictions given explicit test feature rows
    test_preds = model.predict(test_ds)
    assert len(test_preds) == 5
    assert all(isinstance(p, float) and math.isfinite(p) for p in test_preds)


# ---------------------------------------------------------------------------
# 2. RidgeRegressionForecaster Tests
# ---------------------------------------------------------------------------


def test_ridge_regression_training_and_alpha() -> None:
    """Verify RidgeRegressionForecaster training, alpha configuration, and predictions."""
    train_ds = make_feature_dataset(n_samples=15)
    test_ds = make_feature_dataset(n_samples=4, start_date=date(2026, 3, 20))

    # Default alpha = 1.0
    ridge_default = RidgeRegressionForecaster()
    assert ridge_default.name == "RidgeRegressionForecaster"
    assert ridge_default.alpha == 1.0

    # Custom alpha = 2.5
    ridge_custom = RidgeRegressionForecaster(alpha=2.5)
    assert ridge_custom.alpha == 2.5

    ridge_custom.fit(train_ds)
    assert ridge_custom.is_fitted is True
    assert len(ridge_custom.coef_) == len(FEATURE_NAMES)

    preds = ridge_custom.predict(test_ds)
    assert len(preds) == 4
    assert all(math.isfinite(p) for p in preds)


@pytest.mark.parametrize("invalid_alpha", [0.0, -1.0, -0.01, math.nan, math.inf, -math.inf, True, False, "1.0", None])
def test_invalid_alpha_rejected(invalid_alpha: Any) -> None:
    """Ridge alpha must be a finite positive number."""
    with pytest.raises((ValueError, TypeError), match="finite positive number"):
        RidgeRegressionForecaster(alpha=invalid_alpha)


# ---------------------------------------------------------------------------
# 3. Unfitted Model and Horizon Validation
# ---------------------------------------------------------------------------


def test_unfitted_prediction_rejected() -> None:
    """Calling predict on unfitted regression forecasters must raise ModelNotFittedError."""
    lr = LinearRegressionForecaster()
    ridge = RidgeRegressionForecaster()

    with pytest.raises(ModelNotFittedError, match="not been fitted"):
        lr.predict(horizon=1)

    with pytest.raises(ModelNotFittedError, match="not been fitted"):
        ridge.predict(horizon=1)

    with pytest.raises(ModelNotFittedError):
        _ = lr.coef_

    with pytest.raises(ModelNotFittedError):
        _ = lr.intercept_


@pytest.mark.parametrize("invalid_horizon", [0, -1, 2, 5, 10, True, False, "1", None])
def test_invalid_prediction_horizons(invalid_horizon: Any) -> None:
    """Supervised models must reject horizons != 1 without recursive multi-step generation."""
    train_ds = make_feature_dataset(n_samples=10)
    model = LinearRegressionForecaster().fit(train_ds)

    with pytest.raises(InvalidHorizonError):
        model.predict(horizon=invalid_horizon)


# ---------------------------------------------------------------------------
# 4. Input Validation & Error Handling
# ---------------------------------------------------------------------------


def test_empty_and_invalid_training_data_rejected() -> None:
    """Empty FeatureDataset or invalid types must be rejected during fit."""
    model = LinearRegressionForecaster()

    empty_feat_ds = FeatureDataset(
        dates=(),
        feature_names=FEATURE_NAMES,
        feature_rows=(),
        target_rates=(),
        source_currency="EUR",
        target_currency="USD",
    )
    with pytest.raises(InsufficientDataError, match="empty FeatureDataset"):
        model.fit(empty_feat_ds)

    # Passing raw TimeSeriesDataset directly to regression model must be rejected with helpful error
    ts_ds = TimeSeriesDataset(
        dates=(date(2026, 3, 1), date(2026, 3, 2)),
        rates=(1.08, 1.09),
        source_currency="EUR",
        target_currency="USD",
    )
    with pytest.raises(TypeError, match="Expected FeatureDataset"):
        model.fit(ts_ds)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="Expected FeatureDataset"):
        model.fit([1.08, 1.09])  # type: ignore[arg-type]


def test_feature_dimensionality_and_value_validation() -> None:
    """predict() must validate input feature dimensions and reject non-finite/non-numeric values."""
    train_ds = make_feature_dataset(n_samples=10)
    model = RidgeRegressionForecaster().fit(train_ds)

    # Mismatched column count: 5 features instead of 7
    bad_dim_row = [(1.0, 2.0, 3.0, 4.0, 5.0)]
    with pytest.raises(ValueError, match="dimension mismatch"):
        model.predict(bad_dim_row)

    # Non-finite values
    nan_row = [(1.0, 2.0, 3.0, math.nan, 5.0, 6.0, 7.0)]
    with pytest.raises(ValueError, match="Non-finite feature value"):
        model.predict(nan_row)

    # Boolean values
    bool_row = [(1.0, 2.0, 3.0, True, 5.0, 6.0, 7.0)]
    with pytest.raises(TypeError, match="must be numeric"):
        model.predict(bool_row)

    # Empty sequence
    with pytest.raises(ValueError, match="cannot be empty"):
        model.predict([])


# ---------------------------------------------------------------------------
# 5. Scaler and Training / Test Isolation Proofs
# ---------------------------------------------------------------------------


def test_scaler_fitted_strictly_on_training_data() -> None:
    """Verify that feature scaler parameters (mean_, scale_) reflect ONLY training data."""
    # Training data centered around ~10.0
    train_rows = tuple(tuple(10.0 + (j * 0.1) for j in range(len(FEATURE_NAMES))) for _ in range(10))
    train_ds = FeatureDataset(
        dates=tuple(date(2026, 3, 1) + timedelta(days=i) for i in range(10)),
        feature_names=FEATURE_NAMES,
        feature_rows=train_rows,
        target_rates=tuple(10.5 for _ in range(10)),
        source_currency="EUR",
        target_currency="USD",
    )

    # Test data centered around ~100.0 (an order of magnitude higher)
    test_rows = tuple(tuple(100.0 + (j * 0.1) for j in range(len(FEATURE_NAMES))) for _ in range(5))
    test_ds = FeatureDataset(
        dates=tuple(date(2026, 3, 15) + timedelta(days=i) for i in range(5)),
        feature_names=FEATURE_NAMES,
        feature_rows=test_rows,
        target_rates=tuple(100.5 for _ in range(5)),
        source_currency="EUR",
        target_currency="USD",
    )

    model = LinearRegressionForecaster().fit(train_ds)
    assert model.scaler is not None

    # Scaler mean must match training features (~10.x), NOT test features (~100.x)
    initial_mean = np.copy(model.scaler.mean_)
    assert pytest.approx(initial_mean[0]) == 10.0

    # Predict on test data
    preds = model.predict(test_ds)
    assert len(preds) == 5

    # Post-prediction check: Scaler mean must be strictly UNCHANGED
    np.testing.assert_array_equal(model.scaler.mean_, initial_mean)


# ---------------------------------------------------------------------------
# 6. Evaluation Integration
# ---------------------------------------------------------------------------


def test_evaluate_regression_model_pipeline() -> None:
    """Verify evaluate_regression_model produces valid EvaluationResult."""
    train_ds = make_feature_dataset(n_samples=12, base_rate=1.08)
    test_ds = make_feature_dataset(n_samples=4, base_rate=1.10, start_date=date(2026, 3, 15))

    model = RidgeRegressionForecaster(alpha=1.0)
    result = evaluate_regression_model(model, train_ds, test_ds)

    assert isinstance(result, EvaluationResult)
    assert result.model_name == "RidgeRegressionForecaster"
    assert result.actual_values == test_ds.target_rates
    assert len(result.predicted_values) == 4
    assert result.mae >= 0.0
    assert result.rmse >= 0.0
    assert math.isfinite(result.mae)
    assert math.isfinite(result.rmse)


def test_evaluate_model_routes_feature_dataset() -> None:
    """Verify existing evaluate_model seamlessly routes FeatureDataset to regression evaluation."""
    train_ds = make_feature_dataset(n_samples=10)
    test_ds = make_feature_dataset(n_samples=3, start_date=date(2026, 3, 15))

    model = LinearRegressionForecaster()
    result = evaluate_model(model, train_ds, test=test_ds)

    assert isinstance(result, EvaluationResult)
    assert result.model_name == "LinearRegressionForecaster"
    assert result.actual_values == test_ds.target_rates


def test_evaluate_regression_model_empty_test_rejected() -> None:
    """Empty test partition must raise MetricError."""
    train_ds = make_feature_dataset(n_samples=10)
    empty_test_ds = FeatureDataset(
        dates=(),
        feature_names=FEATURE_NAMES,
        feature_rows=(),
        target_rates=(),
        source_currency="EUR",
        target_currency="USD",
    )
    model = RidgeRegressionForecaster()
    with pytest.raises(MetricError, match="must contain at least one observation"):
        evaluate_regression_model(model, train_ds, empty_test_ds)


# ---------------------------------------------------------------------------
# 7. Baseline Models Invariance Check
# ---------------------------------------------------------------------------


def test_existing_baseline_models_remain_functional() -> None:
    """Ensure PersistenceForecaster and MeanForecaster continue functioning unchanged."""
    ts_train = TimeSeriesDataset(
        dates=(date(2026, 3, 1), date(2026, 3, 2), date(2026, 3, 3)),
        rates=(1.08, 1.09, 1.10),
        source_currency="EUR",
        target_currency="USD",
    )
    ts_test = TimeSeriesDataset(
        dates=(date(2026, 3, 4), date(2026, 3, 5)),
        rates=(1.11, 1.12),
        source_currency="EUR",
        target_currency="USD",
    )
    split = TrainTestSplit(train=ts_train, test=ts_test)

    # Persistence baseline
    p_model = PersistenceForecaster()
    p_res = evaluate_model(p_model, split)
    assert p_res.model_name == "PersistenceForecaster"
    assert p_res.predicted_values == (1.10, 1.10)

    # Mean baseline
    m_model = MeanForecaster()
    m_res = evaluate_model(m_model, split)
    assert m_res.model_name == "MeanForecaster"
    assert m_res.predicted_values == pytest.approx((1.09, 1.09))


def test_base_regression_forecaster_inheritance() -> None:
    """Verify class hierarchy conformance."""
    assert issubclass(BaseRegressionForecaster, BaseForecaster)
    assert issubclass(LinearRegressionForecaster, BaseRegressionForecaster)
    assert issubclass(RidgeRegressionForecaster, BaseRegressionForecaster)


# ---------------------------------------------------------------------------
# 8. Audit Verification Tests: Alignment & Forecast Origin
# ---------------------------------------------------------------------------


def test_feature_target_alignment_and_training_exclusion() -> None:
    """Audit verification: ensure test targets are strictly aligned and train targets are excluded."""
    train_ds = make_feature_dataset(n_samples=8, base_rate=1.0)
    test_ds = make_feature_dataset(n_samples=4, base_rate=2.0, start_date=date(2026, 3, 10))

    model = LinearRegressionForecaster()
    result = evaluate_regression_model(model, train_ds, test_ds)

    # 1. Exact alignment with test targets
    assert result.actual_values == test_ds.target_rates
    assert len(result.actual_values) == len(test_ds)

    # 2. Strict exclusion of all training targets
    for train_target in train_ds.target_rates:
        assert train_target not in result.actual_values


def test_autonomous_prediction_uses_final_training_row_deterministically() -> None:
    """Audit verification: predict(horizon=1) without features uses final training row deterministically."""
    train_ds = make_feature_dataset(n_samples=10, base_rate=1.08)

    model = RidgeRegressionForecaster(alpha=1.0).fit(train_ds)

    # Prediction with horizon=1 (no features supplied)
    auto_pred = model.predict(horizon=1)

    # Prediction when explicitly supplying the final training feature row
    explicit_pred = model.predict([train_ds.feature_rows[-1]])

    assert auto_pred == explicit_pred
    assert len(auto_pred) == 1
    assert math.isfinite(auto_pred[0])
