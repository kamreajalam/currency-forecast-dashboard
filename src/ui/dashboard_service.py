"""Backward-compatible re-export shim pointing to `src.core.intelligence`.

Shared framework-independent currency intelligence services now live in
`src.core.intelligence`. Importing this module no longer triggers Streamlit imports.
"""

from __future__ import annotations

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
    _compute_daily_log_return_volatility_pct,
    _normalize_currency_code,
    _read_csv_rows,
    build_currency_insights,
    compute_historical_summary,
    compute_multi_pair_summary_rows,
    load_research_benchmarks,
)

__all__ = [
    "CORE_COMPARISON_PAIRS",
    "DEFAULT_FORECAST_WINDOW_DAYS",
    "DEFAULT_HISTORY_WINDOW_DAYS",
    "DEFAULT_OVERVIEW_LOOKBACK_DAYS",
    "DEFAULT_WATCHLIST_PAIRS",
    "ECB_DATA_SOURCE_LABEL",
    "EXPERIMENTS_DIR",
    "MAX_UI_FORECAST_HORIZON",
    "CurrencyCatalog",
    "CurrencyDashboardService",
    "CurrencyInsightsSummary",
    "ForecastDashboardBundle",
    "ForecastStepPoint",
    "HistoricalAnalysisResult",
    "HistoricalSummaryStats",
    "MultiPairComparisonResult",
    "PairOverviewSnapshot",
    "ResearchExperimentBenchmarks",
    "WatchlistItem",
    "_compute_daily_log_return_volatility_pct",
    "_normalize_currency_code",
    "_read_csv_rows",
    "build_currency_insights",
    "compute_historical_summary",
    "compute_multi_pair_summary_rows",
    "load_research_benchmarks",
]
