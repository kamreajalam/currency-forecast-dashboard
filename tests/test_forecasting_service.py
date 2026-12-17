"""Unit tests for Currency Intelligence Forecasting Service and Pipeline (Phase 2F)."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError
from datetime import date, timedelta
from typing import Any, Self
from unittest.mock import MagicMock

import pytest

from src.api.frankfurter import (
    FrankfurterAPIError,
    FrankfurterConnectionError,
)
from src.core.forecasting import (
    ForecastingError,
    ForecastingService,
    ForecastResult,
    InsufficientObservationsError,
    ModelSelectionError,
    fit_and_forecast_final_model,
    get_default_forecasting_models,
    select_best_model,
)
from src.core.history import (
    EmptyHistoricalDataError,
    HistoricalObservation,
    HistoricalRateSeries,
    HistoricalRateService,
)
from src.ml.dataset import (
    InsufficientDataError,
    TimeSeriesDataset,
)
from src.ml.models import (
    BaseForecaster,
    MeanForecaster,
    PersistenceForecaster,
)
from src.ml.regression import (
    LinearRegressionForecaster,
    RidgeRegressionForecaster,
)
from src.ml.walk_forward import (
    FoldResult,
    ModelWalkForwardResult,
    WalkForwardComparison,
)

# ---------------------------------------------------------------------------
# Test Helpers & Synthetic Data Generators
# ---------------------------------------------------------------------------


def make_synthetic_series(
    n_samples: int = 15,
    base_rate: float = 1.08,
    step: float = 0.005,
    start_date: date = date(2026, 3, 1),
    source: str = "EUR",
    target: str = "USD",
) -> HistoricalRateSeries:
    """Generate a clean synthetic HistoricalRateSeries for mocking."""
    observations = tuple(
        HistoricalObservation(
            date=start_date + timedelta(days=i),
            rate=round(base_rate + (i * step), 4),
        )
        for i in range(n_samples)
    )
    return HistoricalRateSeries(
        source_currency=source,
        target_currency=target,
        start_date=start_date,
        end_date=observations[-1].date,
        observations=observations,
    )


def make_synthetic_dataset(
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


def make_dummy_comparison(
    model_metrics: list[tuple[str, float, float]],
    target_date: date = date(2026, 3, 15),
    actual_rate: float = 1.10,
    n_folds: int = 1,
) -> WalkForwardComparison:
    """Construct a synthetic WalkForwardComparison with prescribed MAE, RMSE, and fold count."""
    model_results: list[ModelWalkForwardResult] = []
    target_dates = tuple(target_date + timedelta(days=f) for f in range(n_folds))
    actual_rates = tuple(actual_rate for _ in range(n_folds))

    for name, mae, rmse in model_metrics:
        folds = []
        for f in range(n_folds):
            t_date = target_dates[f]
            pred_rate = actual_rate + mae
            abs_err = abs(actual_rate - pred_rate)
            sq_err = (actual_rate - pred_rate) ** 2
            fold = FoldResult(
                model_name=name,
                fold_index=f,
                train_start_date=t_date - timedelta(days=10),
                train_end_date=t_date - timedelta(days=1),
                target_date=t_date,
                actual_rate=actual_rate,
                predicted_rate=pred_rate,
                absolute_error=abs_err,
                squared_error=sq_err,
            )
            folds.append(fold)
        res = ModelWalkForwardResult(
            model_name=name,
            folds=tuple(folds),
            mae=mae,
            rmse=rmse,
        )
        model_results.append(res)

    return WalkForwardComparison(
        model_results=tuple(model_results),
        target_dates=target_dates,
        actual_rates=actual_rates,
    )


class FailingForecastModel(BaseForecaster):
    """Forecasting model that produces non-finite or invalid rates for testing."""

    def __init__(self, return_value: float = -1.0) -> None:
        self.return_value = return_value
        self._is_fitted: bool = False

    @property
    def name(self) -> str:
        return "FailingModel"

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    def fit(self, dataset: Any) -> Self:
        self._is_fitted = True
        return self

    def predict(self, horizon: int = 1) -> tuple[float, ...]:
        return (self.return_value,)


class FailingFitModel(BaseForecaster):
    """Forecasting model whose fit() raises an unhandled exception for audit testing."""

    def __init__(self) -> None:
        self._is_fitted: bool = False

    @property
    def name(self) -> str:
        return "FailingFitModel"

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    def fit(self, dataset: Any) -> Self:
        raise RuntimeError("Deliberate fit failure in audit test.")

    def predict(self, horizon: int = 1) -> tuple[float, ...]:
        return (1.0,)


# ---------------------------------------------------------------------------
# Test Suites
# ---------------------------------------------------------------------------


class TestForecastingServiceInitialization:
    """Tests for ForecastingService initialization and dependency injection."""

    def test_default_initialization(self) -> None:
        """Verify default initialization creates an internal HistoricalRateService."""
        service = ForecastingService()
        assert isinstance(service.history_service, HistoricalRateService)
        default_models = get_default_forecasting_models()
        assert len(default_models) == 4

    def test_custom_injected_history_service(self) -> None:
        """Verify dependency injection correctly stores the supplied history service."""
        mock_history = MagicMock(spec=HistoricalRateService)
        service = ForecastingService(history_service=mock_history)
        assert service.history_service is mock_history


class TestEndToEndForecasting:
    """Tests for end-to-end forecasting with simulated historical data."""

    def test_end_to_end_forecasting_pipeline(self) -> None:
        """Test full forecasting pipeline across all 4 models and verify ForecastResult."""
        mock_history = MagicMock(spec=HistoricalRateService)
        series = make_synthetic_series(n_samples=16)
        mock_history.get_historical_series.return_value = series

        service = ForecastingService(history_service=mock_history)
        result = service.forecast_currency_pair(
            source_currency="EUR",
            target_currency="USD",
            start_date="2026-03-01",
            end_date="2026-03-16",
        )

        assert isinstance(result, ForecastResult)
        assert result.source_currency == "EUR"
        assert result.target_currency == "USD"
        assert result.last_observation_date == series.observations[-1].date
        assert result.last_observed_rate == series.observations[-1].rate
        assert math.isfinite(result.forecast_rate)
        assert result.forecast_rate > 0.0
        assert result.forecast_horizon == 1
        assert result.target_date is None
        assert result.historical_observations_count == 16
        assert result.validation_folds_count == 6  # 16 - 10 = 6 folds

        # Ensure all 4 models were evaluated
        compared_names = {r.model_name for r in result.model_comparison.model_results}
        assert compared_names == {
            "PersistenceForecaster",
            "MeanForecaster",
            "LinearRegressionForecaster",
            "RidgeRegressionForecaster",
        }
        assert result.selected_model_name in compared_names
        assert result.walk_forward_mae >= 0.0
        assert result.walk_forward_rmse >= 0.0

    def test_forecast_time_series_direct(self) -> None:
        """Verify forecasting directly from an existing TimeSeriesDataset."""
        service = ForecastingService()
        dataset = make_synthetic_dataset(n_samples=18)
        result = service.forecast_time_series(dataset)

        assert isinstance(result, ForecastResult)
        assert result.historical_observations_count == 18
        assert result.validation_folds_count == 8
        assert result.warning_message is None  # >= 5 folds


class TestModelSelection:
    """Tests for automated model selection hierarchy and tie-breaking."""

    def test_selection_by_lowest_mae(self) -> None:
        """Verify model with strictly lowest MAE is selected."""
        comparison = make_dummy_comparison([
            ("ModelA", 0.05, 0.08),
            ("ModelB", 0.02, 0.04),  # Lowest MAE
            ("ModelC", 0.04, 0.03),
        ])
        best = select_best_model(comparison)
        assert best.model_name == "ModelB"

    def test_selection_rmse_tie_breaker(self) -> None:
        """Verify equal MAE is broken by strictly lowest RMSE."""
        comparison = make_dummy_comparison([
            ("ModelA", 0.05, 0.08),
            ("ModelB", 0.05, 0.06),  # Equal MAE, lower RMSE
            ("ModelC", 0.07, 0.09),
        ])
        best = select_best_model(comparison)
        assert best.model_name == "ModelB"

    def test_selection_deterministic_order_tie_breaker(self) -> None:
        """Verify equal MAE and equal RMSE preserve deterministic evaluation order."""
        comparison_1 = make_dummy_comparison([
            ("ModelFirst", 0.05, 0.06),
            ("ModelSecond", 0.05, 0.06),
        ])
        best_1 = select_best_model(comparison_1)
        assert best_1.model_name == "ModelFirst"

        comparison_2 = make_dummy_comparison([
            ("ModelSecond", 0.05, 0.06),
            ("ModelFirst", 0.05, 0.06),
        ])
        best_2 = select_best_model(comparison_2)
        assert best_2.model_name == "ModelSecond"

    def test_selection_empty_comparison_raises(self) -> None:
        """Verify selecting from comparison without model results raises ModelSelectionError."""
        dummy = MagicMock(spec=WalkForwardComparison)
        dummy.model_results = ()
        with pytest.raises(ModelSelectionError, match="Cannot select best model"):
            select_best_model(dummy)


class TestFinalModelFitting:
    """Tests for fitting winning model on all data and generating next-step forecast."""

    def test_final_model_refit_persistence(self) -> None:
        """Verify PersistenceForecaster correctly carries forward the last rate."""
        dataset = make_synthetic_dataset(n_samples=12, base_rate=1.10, step=0.01)
        model = PersistenceForecaster()
        pred = fit_and_forecast_final_model(model, dataset)
        assert pred == dataset.rates[-1]

    def test_final_model_refit_mean(self) -> None:
        """Verify MeanForecaster predicts the arithmetic average of all observations."""
        dataset = make_synthetic_dataset(n_samples=12, base_rate=1.10, step=0.01)
        model = MeanForecaster()
        pred = fit_and_forecast_final_model(model, dataset)
        expected_mean = sum(dataset.rates) / len(dataset.rates)
        assert math.isclose(pred, expected_mean, rel_tol=1e-6)

    def test_final_model_refit_linear_regression(self) -> None:
        """Verify LinearRegressionForecaster fits on all data and predicts finite next rate."""
        dataset = make_synthetic_dataset(n_samples=15, base_rate=1.10, step=0.005)
        model = LinearRegressionForecaster()
        pred = fit_and_forecast_final_model(model, dataset, lookback=3)
        assert math.isfinite(pred)
        assert pred > 0.0

    def test_final_model_refit_ridge_regression(self) -> None:
        """Verify RidgeRegressionForecaster fits on all data and predicts finite next rate."""
        dataset = make_synthetic_dataset(n_samples=15, base_rate=1.10, step=0.005)
        model = RidgeRegressionForecaster(alpha=1.0)
        pred = fit_and_forecast_final_model(model, dataset, lookback=3)
        assert math.isfinite(pred)
        assert pred > 0.0

    def test_invalid_forecast_output_rejected(self) -> None:
        """Verify non-finite or non-positive forecast rate raises ForecastingError."""
        dataset = make_synthetic_dataset(n_samples=12)
        failing_model_neg = FailingForecastModel(return_value=-0.5)
        with pytest.raises(ForecastingError, match="invalid forecast rate"):
            fit_and_forecast_final_model(failing_model_neg, dataset)

        failing_model_nan = FailingForecastModel(return_value=float("nan"))
        with pytest.raises(ForecastingError, match="invalid forecast rate"):
            fit_and_forecast_final_model(failing_model_nan, dataset)

    def test_unsupported_model_type_raises(self) -> None:
        """Verify passing non-BaseForecaster object raises TypeError."""
        dataset = make_synthetic_dataset(n_samples=12)
        with pytest.raises(TypeError, match="Expected BaseForecaster"):
            fit_and_forecast_final_model("not_a_model", dataset)  # type: ignore[arg-type]


class TestInsufficientDataAndErrorPropagation:
    """Tests for edge cases, insufficient observations, and API error propagation."""

    def test_insufficient_observations_raises(self) -> None:
        """Verify dataset with fewer than min_train_size + 1 raises InsufficientObservationsError."""
        mock_history = MagicMock(spec=HistoricalRateService)
        # 8 observations is less than 10 + 1 = 11 required
        series = make_synthetic_series(n_samples=8)
        mock_history.get_historical_series.return_value = series

        service = ForecastingService(history_service=mock_history)
        with pytest.raises(InsufficientObservationsError, match="requires at least 11 observations"):
            service.forecast_currency_pair("EUR", "USD", "2026-03-01", "2026-03-08")

        # Verify it inherits from both InsufficientDataError and ForecastingError
        try:
            service.forecast_currency_pair("EUR", "USD", "2026-03-01", "2026-03-08")
        except InsufficientObservationsError as exc:
            assert isinstance(exc, InsufficientDataError)
            assert isinstance(exc, ForecastingError)

    def test_empty_historical_data_propagation(self) -> None:
        """Verify EmptyHistoricalDataError from HistoricalRateService is propagated cleanly."""
        mock_history = MagicMock(spec=HistoricalRateService)
        mock_history.get_historical_series.side_effect = EmptyHistoricalDataError("No data found.")

        service = ForecastingService(history_service=mock_history)
        with pytest.raises(EmptyHistoricalDataError, match="No data found"):
            service.forecast_currency_pair("EUR", "USD", "2026-03-01", "2026-03-08")

    def test_api_network_exception_propagation(self) -> None:
        """Verify FrankfurterConnectionError propagates without being masked."""
        mock_history = MagicMock(spec=HistoricalRateService)
        mock_history.get_historical_series.side_effect = FrankfurterConnectionError("Connection timeout.")

        service = ForecastingService(history_service=mock_history)
        with pytest.raises(FrankfurterConnectionError, match="Connection timeout"):
            service.forecast_currency_pair("EUR", "USD", "2026-03-01", "2026-03-08")

    def test_api_http_exception_propagation(self) -> None:
        """Verify FrankfurterAPIError propagates without being masked."""
        mock_history = MagicMock(spec=HistoricalRateService)
        mock_history.get_historical_series.side_effect = FrankfurterAPIError("Bad request: 400")

        service = ForecastingService(history_service=mock_history)
        with pytest.raises(FrankfurterAPIError, match="Bad request"):
            service.forecast_currency_pair("EUR", "USD", "2026-03-01", "2026-03-08")


class TestCustomModelsAndWarnings:
    """Tests for custom model selection and contextual warning generation."""

    def test_custom_models_sequence_support(self) -> None:
        """Verify callers can pass a custom subset of candidate models."""
        dataset = make_synthetic_dataset(n_samples=15)
        service = ForecastingService()
        custom_models = (PersistenceForecaster(), MeanForecaster())

        result = service.forecast_time_series(dataset, models=custom_models)
        compared_names = {r.model_name for r in result.model_comparison.model_results}
        assert compared_names == {"PersistenceForecaster", "MeanForecaster"}
        assert result.selected_model_name in compared_names

    def test_warning_message_on_low_fold_count(self) -> None:
        """Verify warning message is produced when fold count is less than 5."""
        # 12 observations with min_train_size=10 -> 2 folds (< 5)
        dataset = make_synthetic_dataset(n_samples=12)
        service = ForecastingService()
        result = service.forecast_time_series(dataset, min_train_size=10)

        assert result.validation_folds_count == 2
        assert result.warning_message is not None
        assert "Limited validation folds" in result.warning_message

    def test_no_warning_message_on_sufficient_folds(self) -> None:
        """Verify warning message is None when fold count is >= 5."""
        # 16 observations with min_train_size=10 -> 6 folds (>= 5)
        dataset = make_synthetic_dataset(n_samples=16)
        service = ForecastingService()
        result = service.forecast_time_series(dataset, min_train_size=10)

        assert result.validation_folds_count == 6
        assert result.warning_message is None


class TestForecastResultPropertiesAndImmutability:
    """Tests for ForecastResult immutability, helper properties, and serialization."""

    def test_forecast_result_is_frozen(self) -> None:
        """Verify modifying fields on ForecastResult raises FrozenInstanceError."""
        dataset = make_synthetic_dataset(n_samples=15)
        service = ForecastingService()
        result = service.forecast_time_series(dataset)

        with pytest.raises(FrozenInstanceError):
            result.forecast_rate = 1.99  # type: ignore[misc]

    def test_helper_properties_and_serialization(self) -> None:
        """Verify predicted_change, predicted_pct_change, and to_dict() correctness."""
        dataset = make_synthetic_dataset(n_samples=15)
        service = ForecastingService()
        result = service.forecast_time_series(dataset)

        expected_change = result.forecast_rate - result.last_observed_rate
        assert math.isclose(result.predicted_change, expected_change, rel_tol=1e-7)

        expected_pct = (expected_change / result.last_observed_rate) * 100.0
        assert math.isclose(result.predicted_pct_change, expected_pct, rel_tol=1e-7)

        res_dict = result.to_dict()
        assert res_dict["source_currency"] == result.source_currency
        assert res_dict["target_currency"] == result.target_currency
        assert res_dict["forecast_rate"] == result.forecast_rate
        assert res_dict["last_observed_rate"] == result.last_observed_rate
        assert res_dict["predicted_change"] == result.predicted_change
        assert res_dict["predicted_pct_change"] == result.predicted_pct_change
        assert res_dict["selected_model_name"] == result.selected_model_name
        assert res_dict["target_date"] is None


class TestValidationAndEdgeCases:
    """Tests for input validation and invariant enforcement."""

    def test_invalid_dataset_type_rejected(self) -> None:
        """Verify passing non-TimeSeriesDataset raises TypeError."""
        service = ForecastingService()
        with pytest.raises(TypeError, match="Expected TimeSeriesDataset"):
            service.forecast_time_series("invalid_dataset")  # type: ignore[arg-type]

    def test_empty_models_sequence_rejected(self) -> None:
        """Verify passing empty models tuple raises ValueError."""
        dataset = make_synthetic_dataset(n_samples=15)
        service = ForecastingService()
        with pytest.raises(ValueError, match="models sequence must not be empty"):
            service.forecast_time_series(dataset, models=())

    def test_invalid_model_element_rejected(self) -> None:
        """Verify non-BaseForecaster item in models raises TypeError."""
        dataset = make_synthetic_dataset(n_samples=15)
        service = ForecastingService()
        with pytest.raises(TypeError, match="must inherit from BaseForecaster"):
            service.forecast_time_series(dataset, models=(PersistenceForecaster(), "invalid_model"))  # type: ignore[arg-type]

    def test_forecast_result_invariants_enforced(self) -> None:
        """Verify ForecastResult.__post_init__ validates rates, horizons, and dates."""
        comparison = make_dummy_comparison([("ModelA", 0.05, 0.06)], n_folds=5)
        valid_date = date(2026, 3, 10)

        # Non-positive rate
        with pytest.raises(ValueError, match="forecast_rate must be finite and positive"):
            ForecastResult(
                source_currency="EUR",
                target_currency="USD",
                last_observation_date=valid_date,
                last_observed_rate=1.05,
                forecast_rate=-1.0,
                selected_model_name="ModelA",
                walk_forward_mae=0.05,
                walk_forward_rmse=0.06,
                model_comparison=comparison,
                historical_observations_count=15,
                validation_folds_count=5,
            )

        # Invalid target_date (not strictly after last_observation_date)
        with pytest.raises(ValueError, match="target_date.*must be strictly after"):
            ForecastResult(
                source_currency="EUR",
                target_currency="USD",
                last_observation_date=valid_date,
                last_observed_rate=1.05,
                forecast_rate=1.06,
                selected_model_name="ModelA",
                walk_forward_mae=0.05,
                walk_forward_rmse=0.06,
                model_comparison=comparison,
                historical_observations_count=15,
                validation_folds_count=5,
                target_date=valid_date,  # Same as last_observation_date
            )

        # Horizon != 1
        with pytest.raises(ValueError, match="forecast_horizon must be 1"):
            ForecastResult(
                source_currency="EUR",
                target_currency="USD",
                last_observation_date=valid_date,
                last_observed_rate=1.05,
                forecast_rate=1.06,
                selected_model_name="ModelA",
                walk_forward_mae=0.05,
                walk_forward_rmse=0.06,
                model_comparison=comparison,
                historical_observations_count=15,
                validation_folds_count=5,
                forecast_horizon=2,
            )

    def test_forecast_result_invalid_currency_code_rejected(self) -> None:
        """Verify malformed or invalid currency codes raise ValueError."""
        comparison = make_dummy_comparison([("ModelA", 0.05, 0.06)], n_folds=5)
        valid_date = date(2026, 3, 10)

        with pytest.raises(ValueError, match="source_currency must be a 3-letter alphabetic currency code"):
            ForecastResult(
                source_currency="US",  # 2 characters
                target_currency="USD",
                last_observation_date=valid_date,
                last_observed_rate=1.05,
                forecast_rate=1.06,
                selected_model_name="ModelA",
                walk_forward_mae=0.05,
                walk_forward_rmse=0.06,
                model_comparison=comparison,
                historical_observations_count=15,
                validation_folds_count=5,
            )

        with pytest.raises(ValueError, match="target_currency must be a 3-letter alphabetic currency code"):
            ForecastResult(
                source_currency="EUR",
                target_currency="US1",  # Non-alphabetic
                last_observation_date=valid_date,
                last_observed_rate=1.05,
                forecast_rate=1.06,
                selected_model_name="ModelA",
                walk_forward_mae=0.05,
                walk_forward_rmse=0.06,
                model_comparison=comparison,
                historical_observations_count=15,
                validation_folds_count=5,
            )

    def test_forecast_result_selected_model_not_in_comparison_rejected(self) -> None:
        """Verify selected_model_name must exist in model_comparison."""
        comparison = make_dummy_comparison([("ModelA", 0.05, 0.06)], n_folds=5)
        valid_date = date(2026, 3, 10)

        with pytest.raises(ValueError, match="selected_model_name 'NonExistentModel' not found"):
            ForecastResult(
                source_currency="EUR",
                target_currency="USD",
                last_observation_date=valid_date,
                last_observed_rate=1.05,
                forecast_rate=1.06,
                selected_model_name="NonExistentModel",
                walk_forward_mae=0.05,
                walk_forward_rmse=0.06,
                model_comparison=comparison,
                historical_observations_count=15,
                validation_folds_count=5,
            )

    def test_forecast_result_fold_count_mismatch_rejected(self) -> None:
        """Verify validation_folds_count must match comparison folds count exactly."""
        comparison = make_dummy_comparison([("ModelA", 0.05, 0.06)], n_folds=5)
        valid_date = date(2026, 3, 10)

        with pytest.raises(ValueError, match=r"validation_folds_count \(3\) must match folds count.*\(5\)"):
            ForecastResult(
                source_currency="EUR",
                target_currency="USD",
                last_observation_date=valid_date,
                last_observed_rate=1.05,
                forecast_rate=1.06,
                selected_model_name="ModelA",
                walk_forward_mae=0.05,
                walk_forward_rmse=0.06,
                model_comparison=comparison,
                historical_observations_count=15,
                validation_folds_count=3,  # Mismatch: comparison has 5
            )

    def test_forecast_result_historical_observations_insufficient_rejected(self) -> None:
        """Verify historical_observations_count must strictly exceed validation_folds_count."""
        comparison = make_dummy_comparison([("ModelA", 0.05, 0.06)], n_folds=5)
        valid_date = date(2026, 3, 10)

        with pytest.raises(ValueError, match="historical_observations_count.*must be strictly greater"):
            ForecastResult(
                source_currency="EUR",
                target_currency="USD",
                last_observation_date=valid_date,
                last_observed_rate=1.05,
                forecast_rate=1.06,
                selected_model_name="ModelA",
                walk_forward_mae=0.05,
                walk_forward_rmse=0.06,
                model_comparison=comparison,
                historical_observations_count=5,  # Equal to fold count
                validation_folds_count=5,
            )

    def test_all_models_identical_validation_targets_and_rates(self) -> None:
        """Verify all models in WalkForwardComparison evaluate over identical targets."""
        dataset = make_synthetic_dataset(n_samples=16)
        service = ForecastingService()
        result = service.forecast_time_series(dataset)

        comparison = result.model_comparison
        target_dates = comparison.target_dates
        actual_rates = comparison.actual_rates

        for m_res in comparison.model_results:
            assert m_res.target_dates == target_dates
            assert m_res.actual_rates == actual_rates
            assert len(m_res.folds) == len(target_dates)

    def test_model_fit_failure_propagates_without_fallback(self) -> None:
        """Verify model fitting errors bubble up immediately without selecting a silent fallback."""
        dataset = make_synthetic_dataset(n_samples=15)
        service = ForecastingService()
        failing_model = FailingFitModel()

        with pytest.raises(RuntimeError, match="Deliberate fit failure in audit test"):
            service.forecast_time_series(dataset, models=(failing_model,))
