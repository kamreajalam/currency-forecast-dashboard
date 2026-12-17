"""Forecasting Service and Model Selection Pipeline.

Orchestrates historical Forex rate retrieval, chronological dataset preparation,
expanding-window walk-forward validation across candidate models, automated
model selection, final model refitting across all historical data available at
the forecast origin, and next-step out-of-sample rate forecasting.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

from src.core.history import (
    HistoricalRateService,
)
from src.ml.dataset import (
    InsufficientDataError,
    TimeSeriesDataset,
    prepare_time_series_dataset,
)
from src.ml.features import (
    DEFAULT_LOOKBACK,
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
from src.ml.walk_forward import (
    DEFAULT_HORIZON,
    DEFAULT_MIN_WALK_FORWARD_TRAIN_SIZE,
    DEFAULT_STEP_SIZE,
    ModelWalkForwardResult,
    WalkForwardComparison,
    build_next_step_features,
    compare_models_walk_forward,
)

# ---------------------------------------------------------------------------
# Custom Exceptions Hierarchy
# ---------------------------------------------------------------------------


class ForecastingError(Exception):
    """Base exception for errors originating in the forecasting service."""


class InsufficientObservationsError(ForecastingError, InsufficientDataError):
    """Raised when observation count is insufficient for walk-forward evaluation and forecasting."""


class ModelSelectionError(ForecastingError):
    """Raised when model comparison or selection fails."""


# ---------------------------------------------------------------------------
# Structured Forecast Result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ForecastResult:
    """Immutable result of model comparison, selection, and final next-step forecast.

    Attributes:
        source_currency: Three-letter ISO base currency code.
        target_currency: Three-letter ISO quote currency code.
        last_observation_date: Calendar date of the most recent historical observation.
        last_observed_rate: Rate recorded on last_observation_date.
        forecast_rate: Model forecast for the immediate next observation.
        selected_model_name: Name of the winning model chosen by walk-forward evaluation.
        walk_forward_mae: Out-of-sample MAE achieved by the winning model.
        walk_forward_rmse: Out-of-sample RMSE achieved by the winning model.
        model_comparison: Complete WalkForwardComparison across all evaluated models.
        historical_observations_count: Total observations available at forecast origin.
        validation_folds_count: Total out-of-sample folds evaluated.
        forecast_horizon: Steps ahead predicted (always 1 for immediate next step).
        target_date: Forecast target date if known, or None to avoid fabricating bank holidays/weekends.
        warning_message: Optional contextual warning (e.g. low fold count).
    """

    source_currency: str
    target_currency: str
    last_observation_date: date
    last_observed_rate: float
    forecast_rate: float
    selected_model_name: str
    walk_forward_mae: float
    walk_forward_rmse: float
    model_comparison: WalkForwardComparison
    historical_observations_count: int
    validation_folds_count: int
    forecast_horizon: int = DEFAULT_HORIZON
    target_date: date | None = None
    warning_message: str | None = None

    def __post_init__(self) -> None:
        """Validate invariant constraints of the forecast result."""
        if (
            not isinstance(self.source_currency, str)
            or len(self.source_currency) != 3
            or not self.source_currency.isalpha()
        ):
            raise ValueError(
                f"source_currency must be a 3-letter alphabetic currency code, got {self.source_currency!r}."
            )
        if (
            not isinstance(self.target_currency, str)
            or len(self.target_currency) != 3
            or not self.target_currency.isalpha()
        ):
            raise ValueError(
                f"target_currency must be a 3-letter alphabetic currency code, got {self.target_currency!r}."
            )
        if not isinstance(self.last_observation_date, date):
            raise TypeError("last_observation_date must be an instance of datetime.date.")
        if not math.isfinite(self.last_observed_rate) or self.last_observed_rate <= 0.0:
            raise ValueError(f"last_observed_rate must be finite and positive, got {self.last_observed_rate}.")
        if not math.isfinite(self.forecast_rate) or self.forecast_rate <= 0.0:
            raise ValueError(f"forecast_rate must be finite and positive, got {self.forecast_rate}.")
        if not self.selected_model_name or not isinstance(self.selected_model_name, str):
            raise ValueError("selected_model_name must be a non-empty string.")
        if not math.isfinite(self.walk_forward_mae) or self.walk_forward_mae < 0.0:
            raise ValueError(f"walk_forward_mae must be finite and non-negative, got {self.walk_forward_mae}.")
        if not math.isfinite(self.walk_forward_rmse) or self.walk_forward_rmse < 0.0:
            raise ValueError(f"walk_forward_rmse must be finite and non-negative, got {self.walk_forward_rmse}.")
        if not isinstance(self.model_comparison, WalkForwardComparison):
            raise TypeError("model_comparison must be an instance of WalkForwardComparison.")

        comparison_model_names = {r.model_name for r in self.model_comparison.model_results}
        if self.selected_model_name not in comparison_model_names:
            raise ValueError(
                f"selected_model_name '{self.selected_model_name}' not found in comparison models: {sorted(comparison_model_names)}."
            )

        selected_res = self.model_comparison.get_result(self.selected_model_name)
        if self.validation_folds_count != len(selected_res.folds):
            raise ValueError(
                f"validation_folds_count ({self.validation_folds_count}) must match folds count in "
                f"model comparison for '{self.selected_model_name}' ({len(selected_res.folds)})."
            )
        if self.historical_observations_count <= self.validation_folds_count:
            raise ValueError(
                f"historical_observations_count ({self.historical_observations_count}) must be strictly "
                f"greater than validation_folds_count ({self.validation_folds_count})."
            )

        if self.forecast_horizon != 1:
            raise ValueError(f"forecast_horizon must be 1, got {self.forecast_horizon}.")
        if self.target_date is not None:
            if not isinstance(self.target_date, date):
                raise TypeError("target_date must be datetime.date or None.")
            if self.target_date <= self.last_observation_date:
                raise ValueError(
                    f"target_date ({self.target_date}) must be strictly after "
                    f"last_observation_date ({self.last_observation_date})."
                )

    @property
    def predicted_change(self) -> float:
        """Return absolute predicted change (forecast_rate - last_observed_rate)."""
        return self.forecast_rate - self.last_observed_rate

    @property
    def predicted_pct_change(self) -> float:
        """Return percentage predicted change relative to last observed rate."""
        return (self.predicted_change / self.last_observed_rate) * 100.0

    def to_dict(self) -> dict[str, Any]:
        """Convert result summary into a JSON-serializable dictionary."""
        return {
            "source_currency": self.source_currency,
            "target_currency": self.target_currency,
            "last_observation_date": self.last_observation_date.isoformat(),
            "last_observed_rate": self.last_observed_rate,
            "forecast_rate": self.forecast_rate,
            "predicted_change": self.predicted_change,
            "predicted_pct_change": self.predicted_pct_change,
            "selected_model_name": self.selected_model_name,
            "walk_forward_mae": self.walk_forward_mae,
            "walk_forward_rmse": self.walk_forward_rmse,
            "historical_observations_count": self.historical_observations_count,
            "validation_folds_count": self.validation_folds_count,
            "forecast_horizon": self.forecast_horizon,
            "target_date": self.target_date.isoformat() if self.target_date else None,
            "warning_message": self.warning_message,
        }


# ---------------------------------------------------------------------------
# Default Candidate Models & Selection Logic
# ---------------------------------------------------------------------------


def get_default_forecasting_models() -> tuple[BaseForecaster, ...]:
    """Return a fresh tuple of the four default forecasting models."""
    return (
        PersistenceForecaster(),
        MeanForecaster(),
        LinearRegressionForecaster(),
        RidgeRegressionForecaster(alpha=1.0),
    )


def select_best_model(comparison: WalkForwardComparison) -> ModelWalkForwardResult:
    """Select winning model based on walk-forward out-of-sample metrics.

    Selection hierarchy:
        1. Primary: Lowest Mean Absolute Error (MAE).
        2. Secondary: Lowest Root Mean Squared Error (RMSE) to break ties.
        3. Deterministic order: First evaluated model in stable order.

    Args:
        comparison: WalkForwardComparison containing evaluated model results.

    Returns:
        The winning ModelWalkForwardResult.

    Raises:
        ModelSelectionError: If comparison has no model results.
    """
    if not comparison.model_results:
        raise ModelSelectionError("Cannot select best model from empty walk-forward comparison.")

    return min(comparison.model_results, key=lambda r: (r.mae, r.rmse))


def fit_and_forecast_final_model(
    model: BaseForecaster,
    dataset: TimeSeriesDataset,
    lookback: int = DEFAULT_LOOKBACK,
) -> float:
    """Fit model on all available historical data and predict immediate next step.

    For baseline models (Persistence, Mean):
        - Fitted directly on full TimeSeriesDataset.
        - Predict next step using predict(horizon=1).

    For regression models (LinearRegression, RidgeRegression):
        - FeatureDataset constructed via build_feature_dataset(dataset, lookback).
        - Fitted on feature dataset (scaler fits strictly on full training features).
        - Next-step features constructed via build_next_step_features(dataset, lookback).
        - Predict next step using predict([next_step_features])[0].

    Args:
        model: BaseForecaster to fit and forecast.
        dataset: Full TimeSeriesDataset available at forecast origin.
        lookback: Feature lookback window (default: 3).

    Returns:
        Predicted exchange rate for the next observation.

    Raises:
        TypeError: If model or dataset is of invalid type.
        ForecastingError: If forecast rate is non-finite or non-positive.
    """
    if not isinstance(model, BaseForecaster):
        raise TypeError(f"Expected BaseForecaster, got {type(model).__name__}.")
    if not isinstance(dataset, TimeSeriesDataset):
        raise TypeError(f"Expected TimeSeriesDataset, got {type(dataset).__name__}.")

    final_model = copy.deepcopy(model)

    if isinstance(final_model, BaseRegressionForecaster):
        train_features = build_feature_dataset(dataset, lookback=lookback)
        final_model.fit(train_features)
        next_step_features = build_next_step_features(dataset, lookback=lookback)
        predictions = final_model.predict([next_step_features])
        pred_rate = float(predictions[0])
    else:
        final_model.fit(dataset)
        predictions = final_model.predict(horizon=1)
        pred_rate = float(predictions[0])

    if not math.isfinite(pred_rate) or pred_rate <= 0.0:
        raise ForecastingError(
            f"Model '{final_model.name}' produced invalid forecast rate: {pred_rate}. "
            "Exchange rate forecasts must be finite and strictly positive."
        )

    return pred_rate


# ---------------------------------------------------------------------------
# High-Level Forecasting Service
# ---------------------------------------------------------------------------


class ForecastingService:
    """High-level domain service for currency forecasting and model benchmarking.

    Orchestrates historical rate retrieval, time-series preparation, expanding-window
    walk-forward validation, automated model selection, final model fitting across all
    historical data, and next-step out-of-sample rate forecasting.
    """

    def __init__(self, history_service: HistoricalRateService | None = None) -> None:
        """Initialize ForecastingService with dependency injection.

        Args:
            history_service: Optional HistoricalRateService. If None, default instance is created.
        """
        self._history_service = history_service if history_service is not None else HistoricalRateService()

    @property
    def history_service(self) -> HistoricalRateService:
        """Return the underlying HistoricalRateService instance."""
        return self._history_service

    def forecast_currency_pair(
        self,
        source_currency: str,
        target_currency: str,
        start_date: str | date,
        end_date: str | date,
        min_train_size: int = DEFAULT_MIN_WALK_FORWARD_TRAIN_SIZE,
        step_size: int = DEFAULT_STEP_SIZE,
        lookback: int = DEFAULT_LOOKBACK,
        models: Sequence[BaseForecaster] | None = None,
    ) -> ForecastResult:
        """Retrieve historical Forex series and produce a validated next-step forecast.

        Args:
            source_currency: Three-letter ISO base currency code.
            target_currency: Three-letter ISO quote currency code.
            start_date: Start date for historical observation window.
            end_date: End date for historical observation window.
            min_train_size: Minimum initial training window size (default: 10).
            step_size: Step size to advance forecast origin (default: 1).
            lookback: Feature lookback window for regression (default: 3).
            models: Optional candidate models sequence. If None, defaults to all four models.

        Returns:
            ForecastResult containing out-of-sample metrics, model comparison, and next forecast.

        Raises:
            EmptyHistoricalDataError: If the remote API returns zero observations for the range.
            InsufficientObservationsError: If observations are fewer than required for validation.
            ForecastingError: If validation, model selection, or forecasting fails.
        """
        raw_series = self._history_service.get_historical_series(
            source_currency=source_currency,
            target_currency=target_currency,
            start_date=start_date,
            end_date=end_date,
        )

        try:
            dataset = prepare_time_series_dataset(raw_series)
        except InsufficientDataError as exc:
            raise InsufficientObservationsError(str(exc)) from exc

        return self.forecast_time_series(
            dataset=dataset,
            min_train_size=min_train_size,
            step_size=step_size,
            lookback=lookback,
            models=models,
        )

    def forecast_time_series(
        self,
        dataset: TimeSeriesDataset,
        min_train_size: int = DEFAULT_MIN_WALK_FORWARD_TRAIN_SIZE,
        step_size: int = DEFAULT_STEP_SIZE,
        lookback: int = DEFAULT_LOOKBACK,
        models: Sequence[BaseForecaster] | None = None,
    ) -> ForecastResult:
        """Execute walk-forward validation and produce a forecast from an existing dataset.

        Args:
            dataset: TimeSeriesDataset containing historical observations.
            min_train_size: Minimum initial training window size (default: 10).
            step_size: Step size to advance forecast origin (default: 1).
            lookback: Feature lookback window (default: 3).
            models: Optional candidate models sequence. If None, defaults to all four models.

        Returns:
            ForecastResult containing out-of-sample metrics, comparison, and next forecast.

        Raises:
            TypeError: If dataset is not a TimeSeriesDataset.
            ValueError: If parameters are invalid or models sequence is empty.
            InsufficientObservationsError: If observations are insufficient.
            ForecastingError: If validation, model selection, or forecasting fails.
        """
        if not isinstance(dataset, TimeSeriesDataset):
            raise TypeError(f"Expected TimeSeriesDataset, got {type(dataset).__name__}.")

        min_required = min_train_size + 1
        if len(dataset) < min_required:
            raise InsufficientObservationsError(
                f"Dataset contains {len(dataset)} observations, but walk-forward validation "
                f"with min_train_size={min_train_size} requires at least {min_required} observations."
            )

        if models is None:
            candidate_models = get_default_forecasting_models()
        else:
            if len(models) == 0:
                raise ValueError("models sequence must not be empty.")
            for m in models:
                if not isinstance(m, BaseForecaster):
                    raise TypeError(f"All candidate models must inherit from BaseForecaster, got {type(m).__name__}.")
            candidate_models = tuple(models)

        # 1. Chronological walk-forward validation across all candidate models
        try:
            comparison = compare_models_walk_forward(
                dataset=dataset,
                models=candidate_models,
                min_train_size=min_train_size,
                step_size=step_size,
                horizon=1,
                lookback=lookback,
            )
        except InsufficientDataError as exc:
            raise InsufficientObservationsError(str(exc)) from exc

        # 2. Automated model selection: primary lowest MAE, secondary lowest RMSE, stable order
        best_result = select_best_model(comparison)
        winning_model = next(m for m in candidate_models if m.name == best_result.model_name)

        # 3. Final model fitting on all historical data available at forecast origin
        forecast_rate = fit_and_forecast_final_model(
            model=winning_model,
            dataset=dataset,
            lookback=lookback,
        )

        validation_folds_count = len(best_result.folds)
        warning_msg: str | None = None
        if validation_folds_count < 5:
            warning_msg = (
                f"Limited validation folds ({validation_folds_count} folds). "
                "Out-of-sample evaluation metrics may have higher statistical variance."
            )

        return ForecastResult(
            source_currency=dataset.source_currency,
            target_currency=dataset.target_currency,
            last_observation_date=dataset.dates[-1],
            last_observed_rate=dataset.rates[-1],
            forecast_rate=forecast_rate,
            selected_model_name=best_result.model_name,
            walk_forward_mae=best_result.mae,
            walk_forward_rmse=best_result.rmse,
            model_comparison=comparison,
            historical_observations_count=len(dataset),
            validation_folds_count=validation_folds_count,
            forecast_horizon=1,
            target_date=None,
            warning_message=warning_msg,
        )
