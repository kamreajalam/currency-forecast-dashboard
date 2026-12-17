"""Core business logic, configuration, and conversion engines."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.core.config import (
        DEFAULT_BASE_CURRENCY,
        DEFAULT_TARGET_CURRENCY,
        POPULAR_CURRENCIES,
    )
    from src.core.converter import ConversionResult, CurrencyConverter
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
        HistoricalDataError,
        HistoricalObservation,
        HistoricalRateSeries,
        HistoricalRateService,
    )

_EXPORT_MAP: dict[str, str] = {
    "DEFAULT_BASE_CURRENCY": "src.core.config",
    "DEFAULT_TARGET_CURRENCY": "src.core.config",
    "POPULAR_CURRENCIES": "src.core.config",
    "ConversionResult": "src.core.converter",
    "CurrencyConverter": "src.core.converter",
    "EmptyHistoricalDataError": "src.core.history",
    "ForecastResult": "src.core.forecasting",
    "ForecastingError": "src.core.forecasting",
    "ForecastingService": "src.core.forecasting",
    "HistoricalDataError": "src.core.history",
    "HistoricalObservation": "src.core.history",
    "HistoricalRateSeries": "src.core.history",
    "HistoricalRateService": "src.core.history",
    "InsufficientObservationsError": "src.core.forecasting",
    "ModelSelectionError": "src.core.forecasting",
    "fit_and_forecast_final_model": "src.core.forecasting",
    "get_default_forecasting_models": "src.core.forecasting",
    "select_best_model": "src.core.forecasting",
}

__all__ = [
    "DEFAULT_BASE_CURRENCY",
    "DEFAULT_TARGET_CURRENCY",
    "POPULAR_CURRENCIES",
    "ConversionResult",
    "CurrencyConverter",
    "EmptyHistoricalDataError",
    "ForecastResult",
    "ForecastingError",
    "ForecastingService",
    "HistoricalDataError",
    "HistoricalObservation",
    "HistoricalRateSeries",
    "HistoricalRateService",
    "InsufficientObservationsError",
    "ModelSelectionError",
    "fit_and_forecast_final_model",
    "get_default_forecasting_models",
    "select_best_model",
]


def __getattr__(name: str) -> Any:
    """Lazily resolve public core exports to prevent cross-package circular imports."""
    module_path = _EXPORT_MAP.get(name)
    if module_path is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module = importlib.import_module(module_path)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Return sorted list of all public exports in the core package."""
    return sorted(__all__)
