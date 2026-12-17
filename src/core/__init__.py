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
    from src.core.intelligence import (
        CORE_COMPARISON_PAIRS,
        DEFAULT_FORECAST_WINDOW_DAYS,
        DEFAULT_HISTORY_WINDOW_DAYS,
        DEFAULT_OVERVIEW_LOOKBACK_DAYS,
        DEFAULT_WATCHLIST_PAIRS,
        ECB_DATA_SOURCE_LABEL,
        EXPERIMENTS_DIR,
        MAX_UI_FORECAST_HORIZON,
        CurrencyCatalog,
        CurrencyDashboardService,
        CurrencyInsightsSummary,
        ForecastDashboardBundle,
        ForecastStepPoint,
        HistoricalAnalysisResult,
        HistoricalSummaryStats,
        MultiPairComparisonResult,
        PairOverviewSnapshot,
        ResearchExperimentBenchmarks,
        WatchlistItem,
        build_currency_insights,
        compute_historical_summary,
        compute_multi_pair_summary_rows,
        load_research_benchmarks,
    )

_EXPORT_MAP: dict[str, str] = {
    "CORE_COMPARISON_PAIRS": "src.core.intelligence",
    "DEFAULT_BASE_CURRENCY": "src.core.config",
    "DEFAULT_FORECAST_WINDOW_DAYS": "src.core.intelligence",
    "DEFAULT_HISTORY_WINDOW_DAYS": "src.core.intelligence",
    "DEFAULT_OVERVIEW_LOOKBACK_DAYS": "src.core.intelligence",
    "DEFAULT_TARGET_CURRENCY": "src.core.config",
    "DEFAULT_WATCHLIST_PAIRS": "src.core.intelligence",
    "ECB_DATA_SOURCE_LABEL": "src.core.intelligence",
    "EXPERIMENTS_DIR": "src.core.intelligence",
    "MAX_UI_FORECAST_HORIZON": "src.core.intelligence",
    "POPULAR_CURRENCIES": "src.core.config",
    "ConversionResult": "src.core.converter",
    "CurrencyCatalog": "src.core.intelligence",
    "CurrencyConverter": "src.core.converter",
    "CurrencyDashboardService": "src.core.intelligence",
    "CurrencyInsightsSummary": "src.core.intelligence",
    "EmptyHistoricalDataError": "src.core.history",
    "ForecastDashboardBundle": "src.core.intelligence",
    "ForecastResult": "src.core.forecasting",
    "ForecastStepPoint": "src.core.intelligence",
    "ForecastingError": "src.core.forecasting",
    "ForecastingService": "src.core.forecasting",
    "HistoricalAnalysisResult": "src.core.intelligence",
    "HistoricalDataError": "src.core.history",
    "HistoricalObservation": "src.core.history",
    "HistoricalRateSeries": "src.core.history",
    "HistoricalRateService": "src.core.history",
    "HistoricalSummaryStats": "src.core.intelligence",
    "InsufficientObservationsError": "src.core.forecasting",
    "ModelSelectionError": "src.core.forecasting",
    "MultiPairComparisonResult": "src.core.intelligence",
    "PairOverviewSnapshot": "src.core.intelligence",
    "ResearchExperimentBenchmarks": "src.core.intelligence",
    "WatchlistItem": "src.core.intelligence",
    "build_currency_insights": "src.core.intelligence",
    "compute_historical_summary": "src.core.intelligence",
    "compute_multi_pair_summary_rows": "src.core.intelligence",
    "fit_and_forecast_final_model": "src.core.forecasting",
    "get_default_forecasting_models": "src.core.forecasting",
    "load_research_benchmarks": "src.core.intelligence",
    "select_best_model": "src.core.forecasting",
}

__all__ = [
    "CORE_COMPARISON_PAIRS",
    "DEFAULT_BASE_CURRENCY",
    "DEFAULT_FORECAST_WINDOW_DAYS",
    "DEFAULT_HISTORY_WINDOW_DAYS",
    "DEFAULT_OVERVIEW_LOOKBACK_DAYS",
    "DEFAULT_TARGET_CURRENCY",
    "DEFAULT_WATCHLIST_PAIRS",
    "ECB_DATA_SOURCE_LABEL",
    "EXPERIMENTS_DIR",
    "MAX_UI_FORECAST_HORIZON",
    "POPULAR_CURRENCIES",
    "ConversionResult",
    "CurrencyCatalog",
    "CurrencyConverter",
    "CurrencyDashboardService",
    "CurrencyInsightsSummary",
    "EmptyHistoricalDataError",
    "ForecastDashboardBundle",
    "ForecastResult",
    "ForecastStepPoint",
    "ForecastingError",
    "ForecastingService",
    "HistoricalAnalysisResult",
    "HistoricalDataError",
    "HistoricalObservation",
    "HistoricalRateSeries",
    "HistoricalRateService",
    "HistoricalSummaryStats",
    "InsufficientObservationsError",
    "ModelSelectionError",
    "MultiPairComparisonResult",
    "PairOverviewSnapshot",
    "ResearchExperimentBenchmarks",
    "WatchlistItem",
    "build_currency_insights",
    "compute_historical_summary",
    "compute_multi_pair_summary_rows",
    "fit_and_forecast_final_model",
    "get_default_forecasting_models",
    "load_research_benchmarks",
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
