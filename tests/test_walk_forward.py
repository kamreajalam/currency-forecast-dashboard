"""Unit tests for chronological walk-forward validation framework (Phase 2E)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date, timedelta
from typing import Any, Self

import pytest

from src.ml.dataset import InsufficientDataError, TimeSeriesDataset
from src.ml.features import (
    DEFAULT_LOOKBACK,
    InsufficientHistoryError,
    build_feature_dataset,
)
from src.ml.models import (
    BaseForecaster,
    PersistenceForecaster,
)
from src.ml.regression import (
    RidgeRegressionForecaster,
)
from src.ml.walk_forward import (
    DEFAULT_HORIZON,
    DEFAULT_MIN_WALK_FORWARD_TRAIN_SIZE,
    DEFAULT_STEP_SIZE,
    FoldResult,
    ModelWalkForwardResult,
    WalkForwardComparison,
    build_next_step_features,
    compare_models_walk_forward,
    walk_forward_evaluate,
)

# ---------------------------------------------------------------------------
# Test Helpers & Fixtures
# ---------------------------------------------------------------------------


def make_timeseries_dataset(
    n_samples: int = 15,
    base_rate: float = 1.08,
    step: float = 0.005,
    start_date: date = date(2026, 3, 1),
    source: str = "EUR",
    target: str = "USD",
) -> TimeSeriesDataset:
    """Generate a clean synthetic TimeSeriesDataset."""
    dates = tuple(start_date + timedelta(days=i) for i in range(n_samples))
    rates = tuple(round(base_rate + (i * step), 4) for i in range(n_samples))
    return TimeSeriesDataset(
        dates=dates,
        rates=rates,
        source_currency=source,
        target_currency=target,
    )


class SpyTrackingForecaster(BaseForecaster):
    """Spy forecaster used to verify training data isolation in walk-forward folds."""

    def __init__(self) -> None:
        self.recorded_train_dates: list[tuple[date, ...]] = []
        self.recorded_train_rates: list[tuple[float, ...]] = []
        self._is_fitted: bool = False

    def __deepcopy__(self, memo: dict[int, Any]) -> SpyTrackingForecaster:
        """Allow spy model to retain reference to recording sinks across deepcopies."""
        cp = SpyTrackingForecaster()
        cp.recorded_train_dates = self.recorded_train_dates
        cp.recorded_train_rates = self.recorded_train_rates
        cp._is_fitted = self._is_fitted
        return cp

    @property
    def name(self) -> str:
        return "SpyTrackingForecaster"

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    def fit(self, dataset: TimeSeriesDataset | Sequence[float]) -> Self:
        if isinstance(dataset, TimeSeriesDataset):
            self.recorded_train_dates.append(dataset.dates)
            self.recorded_train_rates.append(dataset.rates)
        self._is_fitted = True
        return self

    def predict(self, horizon: int = 1) -> tuple[float, ...]:
        return tuple(1.0 for _ in range(horizon))


# ---------------------------------------------------------------------------
# 1. Next-Step Feature Construction Tests
# ---------------------------------------------------------------------------


def test_build_next_step_features_exact_values() -> None:
    """Verify build_next_step_features computes exact values from origin observations."""
    dataset = make_timeseries_dataset(n_samples=5, base_rate=10.0, step=2.0)
    # rates: (10.0, 12.0, 14.0, 16.0, 18.0)
    # Origin is at end of dataset: latest 3 observations are (14.0, 16.0, 18.0)
    features = build_next_step_features(dataset, lookback=3)

    lag_1, lag_2, lag_3, r_mean, r_std, r_change, r_pct_change = features

    assert lag_1 == 18.0
    assert lag_2 == 16.0
    assert lag_3 == 14.0
    assert r_mean == pytest.approx(16.0)

    # Standard deviation of (14, 16, 18): deviations (-2, 0, 2) -> variance (4 + 0 + 4)/2 = 4 -> std = 2.0
    assert r_std == pytest.approx(2.0)
    assert r_change == pytest.approx(2.0)
    assert r_pct_change == pytest.approx((2.0 / 16.0) * 100.0)


def test_next_step_features_differs_from_final_training_row() -> None:
    """Prove that next-step features differ from the final training feature row."""
    dataset = make_timeseries_dataset(n_samples=6)
    train_features = build_feature_dataset(dataset, lookback=3)

    # Final training feature row was constructed from observations (0, 1, 2) or (1, 2, 3) to predict target 5
    last_train_row = train_features.feature_rows[-1]

    # Next-step feature row is constructed from observations (3, 4, 5) to predict unseen target 6
    next_step_row = build_next_step_features(dataset, lookback=3)

    assert next_step_row != last_train_row
    # In next_step_row, lag_1 is the final observation of dataset (index 5)
    assert next_step_row[0] == dataset.rates[-1]
    # In last_train_row, lag_1 is the second-to-last observation (index 4)
    assert last_train_row[0] == dataset.rates[-2]


def test_build_next_step_features_insufficient_history() -> None:
    """Datasets with fewer observations than lookback must raise InsufficientHistoryError."""
    dataset = make_timeseries_dataset(n_samples=2)
    with pytest.raises(InsufficientHistoryError, match="at least 3 are required"):
        build_next_step_features(dataset, lookback=3)


# ---------------------------------------------------------------------------
# 2. Chronological Expanding Window & Alignment Tests
# ---------------------------------------------------------------------------


def test_chronological_expanding_windows_and_alignment() -> None:
    """Verify expanding training windows and strict forecast-origin date alignment."""
    n_samples = 15
    dataset = make_timeseries_dataset(n_samples=n_samples)
    min_train_size = 10
    step_size = 1

    model = PersistenceForecaster()
    result = walk_forward_evaluate(
        model=model,
        dataset=dataset,
        min_train_size=min_train_size,
        step_size=step_size,
    )

    # 15 observations with min_train_size=10 yields 5 folds (indices 10, 11, 12, 13, 14)
    expected_folds = 5
    assert len(result) == expected_folds

    for i, fold in enumerate(result.folds):
        assert fold.fold_index == i
        assert fold.model_name == "PersistenceForecaster"
        # Train start date is always the initial date (expanding window)
        assert fold.train_start_date == dataset.dates[0]
        # Train end date expands by 1 day per fold
        expected_origin_idx = min_train_size + i - 1
        expected_target_idx = min_train_size + i
        assert fold.train_end_date == dataset.dates[expected_origin_idx]
        assert fold.target_date == dataset.dates[expected_target_idx]
        assert fold.train_end_date < fold.target_date
        assert fold.actual_rate == dataset.rates[expected_target_idx]


def test_no_future_observations_enter_training() -> None:
    """Verify with a spy model that future targets are strictly excluded from training folds."""
    dataset = make_timeseries_dataset(n_samples=14)
    spy = SpyTrackingForecaster()

    walk_forward_evaluate(
        model=spy,
        dataset=dataset,
        min_train_size=10,
        step_size=1,
    )

    assert len(spy.recorded_train_dates) == 4
    for i, train_dates in enumerate(spy.recorded_train_dates):
        target_idx = 10 + i
        target_date = dataset.dates[target_idx]
        target_rate = dataset.rates[target_idx]

        # Target date and rate must NEVER appear in training set
        assert target_date not in train_dates
        assert max(train_dates) < target_date
        assert target_rate not in spy.recorded_train_rates[i]


# ---------------------------------------------------------------------------
# 3. Multi-Model Walk-Forward Benchmarking (All 4 Models)
# ---------------------------------------------------------------------------


def test_compare_models_walk_forward_all_four_models() -> None:
    """Benchmark Persistence, Mean, LinearRegression, and RidgeRegression over identical folds."""
    dataset = make_timeseries_dataset(n_samples=16, base_rate=1.08, step=0.002)

    comparison = compare_models_walk_forward(
        dataset=dataset,
        min_train_size=10,
        step_size=1,
    )

    assert len(comparison.model_results) == 4
    model_names = [r.model_name for r in comparison.model_results]
    assert "PersistenceForecaster" in model_names
    assert "MeanForecaster" in model_names
    assert "LinearRegressionForecaster" in model_names
    assert "RidgeRegressionForecaster" in model_names

    # Check identical forecast origins and actual target observations
    expected_target_dates = dataset.dates[10:]
    expected_actual_rates = dataset.rates[10:]

    assert comparison.target_dates == expected_target_dates
    assert comparison.actual_rates == expected_actual_rates

    for res in comparison.model_results:
        assert res.target_dates == expected_target_dates
        assert res.actual_rates == expected_actual_rates
        assert res.mae >= 0.0
        assert res.rmse >= 0.0
        assert math.isfinite(res.mae)
        assert math.isfinite(res.rmse)

    # Check best model identification
    assert comparison.best_model_by_mae in model_names
    assert comparison.best_model_by_rmse in model_names

    # Check summary table
    summary = comparison.summary()
    assert len(summary) == 4
    # Summary must be sorted by MAE ascending
    for k in range(len(summary) - 1):
        assert summary[k]["mae"] <= summary[k + 1]["mae"]


def test_constant_exchange_rate_series() -> None:
    """When rates are strictly constant, all 4 models must achieve MAE = 0.0 and RMSE = 0.0."""
    dataset = make_timeseries_dataset(n_samples=15, base_rate=85.0, step=0.0)

    comparison = compare_models_walk_forward(
        dataset=dataset,
        min_train_size=10,
        step_size=1,
    )

    for res in comparison.model_results:
        assert res.mae == pytest.approx(0.0)
        assert res.rmse == pytest.approx(0.0)


def test_missing_calendar_dates_preserved() -> None:
    """Ensure natural calendar gaps (weekends) are evaluated without fabricated points."""
    # Weekend gap between Fri (2026-03-06) and Mon (2026-03-09)
    custom_dates = (
        date(2026, 3, 2),   # Mon
        date(2026, 3, 3),   # Tue
        date(2026, 3, 4),   # Wed
        date(2026, 3, 5),   # Thu
        date(2026, 3, 6),   # Fri
        date(2026, 3, 9),   # Mon (skips 7 and 8)
        date(2026, 3, 10),  # Tue
        date(2026, 3, 11),  # Wed
        date(2026, 3, 12),  # Thu
        date(2026, 3, 13),  # Fri
        date(2026, 3, 16),  # Mon (skips 14 and 15)
        date(2026, 3, 17),  # Tue
    )
    rates = tuple(1.08 + (i * 0.005) for i in range(len(custom_dates)))
    dataset = TimeSeriesDataset(
        dates=custom_dates,
        rates=rates,
        source_currency="EUR",
        target_currency="USD",
    )

    result = walk_forward_evaluate(
        model=PersistenceForecaster(),
        dataset=dataset,
        min_train_size=10,
        step_size=1,
    )

    # 12 observations, min_train_size=10 -> 2 folds
    assert len(result) == 2
    assert result.target_dates == (date(2026, 3, 16), date(2026, 3, 17))
    assert date(2026, 3, 7) not in result.target_dates
    assert date(2026, 3, 8) not in result.target_dates
    assert date(2026, 3, 14) not in result.target_dates
    assert date(2026, 3, 15) not in result.target_dates


def test_step_size_parameter() -> None:
    """Verify step_size advances the origin by multiple observations."""
    dataset = make_timeseries_dataset(n_samples=16)
    result = walk_forward_evaluate(
        model=PersistenceForecaster(),
        dataset=dataset,
        min_train_size=10,
        step_size=2,
    )

    # Origins: 10, 12, 14 (3 folds)
    assert len(result) == 3
    assert result.folds[0].target_date == dataset.dates[10]
    assert result.folds[1].target_date == dataset.dates[12]
    assert result.folds[2].target_date == dataset.dates[14]


# ---------------------------------------------------------------------------
# 4. Error Handling & Invariant Validation
# ---------------------------------------------------------------------------


def test_invalid_parameters_rejected() -> None:
    """Parameter boundaries must be strictly validated."""
    dataset = make_timeseries_dataset(n_samples=15)
    model = PersistenceForecaster()

    # Invalid min_train_size < lookback + 1 (4)
    with pytest.raises(ValueError, match="min_train_size must be an integer >= 4"):
        walk_forward_evaluate(model, dataset, min_train_size=3)

    # Invalid step_size < 1
    with pytest.raises(ValueError, match="step_size must be a positive integer >= 1"):
        walk_forward_evaluate(model, dataset, step_size=0)

    # Invalid horizon != 1
    with pytest.raises(ValueError, match="supports 1-step-ahead"):
        walk_forward_evaluate(model, dataset, horizon=2)

    # Invalid lookback < 3
    with pytest.raises(ValueError, match="lookback must be an integer >= 3"):
        walk_forward_evaluate(model, dataset, lookback=2)

    # Insufficient dataset size
    small_dataset = make_timeseries_dataset(n_samples=10)
    with pytest.raises(InsufficientDataError, match="requires at least 11 observations"):
        walk_forward_evaluate(model, small_dataset, min_train_size=10)

    # Invalid types
    with pytest.raises(TypeError, match="Expected BaseForecaster"):
        walk_forward_evaluate("NotAModel", dataset)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="Expected TimeSeriesDataset"):
        walk_forward_evaluate(model, [1.08, 1.09])  # type: ignore[arg-type]


def test_compare_models_empty_list_rejected() -> None:
    """Passing empty models sequence to compare_models_walk_forward must raise ValueError."""
    dataset = make_timeseries_dataset(n_samples=15)
    with pytest.raises(ValueError, match="must not be empty"):
        compare_models_walk_forward(dataset, models=[])


def test_fold_result_post_init_validation() -> None:
    """FoldResult must validate temporal ordering and positive rates."""
    # train_end_date >= target_date
    with pytest.raises(ValueError, match="strictly precede target_date"):
        FoldResult(
            model_name="Test",
            fold_index=0,
            train_start_date=date(2026, 3, 1),
            train_end_date=date(2026, 3, 5),
            target_date=date(2026, 3, 5),  # same date!
            actual_rate=1.0,
            predicted_rate=1.0,
            absolute_error=0.0,
            squared_error=0.0,
        )

    # train_start_date > train_end_date
    with pytest.raises(ValueError, match="cannot be after train_end_date"):
        FoldResult(
            model_name="Test",
            fold_index=0,
            train_start_date=date(2026, 3, 10),
            train_end_date=date(2026, 3, 5),
            target_date=date(2026, 3, 11),
            actual_rate=1.0,
            predicted_rate=1.0,
            absolute_error=0.0,
            squared_error=0.0,
        )


def test_constants_defined() -> None:
    """Verify default constants are exported correctly."""
    assert DEFAULT_MIN_WALK_FORWARD_TRAIN_SIZE == 10
    assert DEFAULT_STEP_SIZE == 1
    assert DEFAULT_HORIZON == 1
    assert DEFAULT_LOOKBACK == 3


# ---------------------------------------------------------------------------
# 5. Focused Audit Tests
# ---------------------------------------------------------------------------


def test_next_step_features_identical_to_equivalent_feature_dataset_row() -> None:
    """Verify build_next_step_features produces the exact 7 features matching build_feature_dataset."""
    # Historical observations available at forecast origin T=5
    history = make_timeseries_dataset(n_samples=5, base_rate=1.08, step=0.003)
    next_step_feat = build_next_step_features(history, lookback=3)

    # Now extend history with an observation at T=5 to compute feature row via build_feature_dataset
    extended = make_timeseries_dataset(n_samples=6, base_rate=1.08, step=0.003)
    feature_ds = build_feature_dataset(extended, lookback=3)

    # The final row of feature_ds is for target T=5 using history up to T=4
    final_row = feature_ds.feature_rows[-1]

    assert len(next_step_feat) == 7
    assert len(final_row) == 7
    assert next_step_feat == final_row

    # Explicit check for all 7 features in exact order
    lag_1, lag_2, lag_3, r_mean, r_std, r_change, r_pct_change = next_step_feat
    assert lag_1 == history.rates[-1]
    assert lag_2 == history.rates[-2]
    assert lag_3 == history.rates[-3]
    assert r_mean == pytest.approx(sum(history.rates[-3:]) / 3.0)
    assert r_std > 0.0
    assert r_change == pytest.approx(history.rates[-1] - history.rates[-2])
    assert r_pct_change == pytest.approx(((history.rates[-1] - history.rates[-2]) / history.rates[-2]) * 100.0)


def test_duplicate_model_names_rejected_in_comparison() -> None:
    """WalkForwardComparison must reject duplicate or ambiguous model names."""
    dataset = make_timeseries_dataset(n_samples=15)
    # Two Ridge models with identical name 'RidgeRegressionForecaster'
    m1 = RidgeRegressionForecaster(alpha=0.5)
    m2 = RidgeRegressionForecaster(alpha=2.0)

    with pytest.raises(ValueError, match="Duplicate or ambiguous model names"):
        compare_models_walk_forward(dataset=dataset, models=[m1, m2])


def test_fold_result_error_invariance_checks() -> None:
    """FoldResult post-init must reject inconsistent absolute_error or squared_error."""
    with pytest.raises(ValueError, match="absolute_error .* must match"):
        FoldResult(
            model_name="Test",
            fold_index=0,
            train_start_date=date(2026, 3, 1),
            train_end_date=date(2026, 3, 5),
            target_date=date(2026, 3, 6),
            actual_rate=1.10,
            predicted_rate=1.08,
            absolute_error=0.50,  # Inconsistent: actual |1.10 - 1.08| = 0.02
            squared_error=0.0004,
        )

    with pytest.raises(ValueError, match="squared_error .* must match"):
        FoldResult(
            model_name="Test",
            fold_index=0,
            train_start_date=date(2026, 3, 1),
            train_end_date=date(2026, 3, 5),
            target_date=date(2026, 3, 6),
            actual_rate=1.10,
            predicted_rate=1.08,
            absolute_error=0.02,
            squared_error=0.05,  # Inconsistent: actual (1.10 - 1.08)^2 = 0.0004
        )


def test_best_model_tie_breaking_behavior() -> None:
    """In the event of metric ties, best_model_by_mae and best_model_by_rmse deterministically return the first."""
    fold_1 = FoldResult(
        model_name="ModelA",
        fold_index=0,
        train_start_date=date(2026, 3, 1),
        train_end_date=date(2026, 3, 5),
        target_date=date(2026, 3, 6),
        actual_rate=1.10,
        predicted_rate=1.08,
        absolute_error=0.02,
        squared_error=0.0004,
    )
    fold_2 = FoldResult(
        model_name="ModelB",
        fold_index=0,
        train_start_date=date(2026, 3, 1),
        train_end_date=date(2026, 3, 5),
        target_date=date(2026, 3, 6),
        actual_rate=1.10,
        predicted_rate=1.08,
        absolute_error=0.02,
        squared_error=0.0004,
    )
    res_a = ModelWalkForwardResult(model_name="ModelA", folds=(fold_1,), mae=0.02, rmse=0.02)
    res_b = ModelWalkForwardResult(model_name="ModelB", folds=(fold_2,), mae=0.02, rmse=0.02)

    comparison = WalkForwardComparison(
        model_results=(res_a, res_b),
        target_dates=(date(2026, 3, 6),),
        actual_rates=(1.10,),
    )
    assert comparison.best_model_by_mae == "ModelA"
    assert comparison.best_model_by_rmse == "ModelA"


def test_model_and_scaler_not_reused_across_folds() -> None:
    """Caller's model instance must remain unfitted after walk_forward_evaluate."""
    dataset = make_timeseries_dataset(n_samples=15)
    model = RidgeRegressionForecaster(alpha=1.0)
    assert model.is_fitted is False

    result = walk_forward_evaluate(model, dataset, min_train_size=10)
    assert len(result) == 5

    # Original model instance remains unfitted, proving deepcopy was used per fold
    assert model.is_fitted is False
    assert model.scaler is None
