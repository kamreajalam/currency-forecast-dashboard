"""Streamlit user interface components, theme helpers, analytics services, and chart builders."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.ui.charts import (
        build_actual_vs_predicted_rows,
        build_actual_vs_predicted_vega_spec,
        build_comparison_table_rows,
        build_forecast_chart_rows,
        build_forecast_vega_spec,
        build_historical_chart_rows,
        build_historical_table_rows,
        build_historical_vega_spec,
        build_mae_bar_vega_spec,
        build_multi_pair_chart_rows,
        build_multi_pair_vega_spec,
        build_watchlist_table_rows,
        compute_axis_rate_format,
    )
    from src.ui.dashboard_service import (
        CORE_COMPARISON_PAIRS,
        DEFAULT_FORECAST_WINDOW_DAYS,
        DEFAULT_HISTORY_WINDOW_DAYS,
        DEFAULT_OVERVIEW_LOOKBACK_DAYS,
        DEFAULT_WATCHLIST_PAIRS,
        ECB_DATA_SOURCE_LABEL,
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
    from src.ui.theme import (
        format_pair_convention,
        format_rate,
        format_signed_rate,
        get_terminal_css,
        render_badge_html,
    )
    from src.ui.views import (
        TOP_NAV_SECTIONS,
        DashboardCallbacks,
        render_forecast_lab_workspace,
        render_market_analytics_workspace,
        render_overview_workspace,
        render_research_centre_workspace,
        render_terminal_header,
    )

_EXPORT_MAP: dict[str, str] = {
    "CORE_COMPARISON_PAIRS": "src.ui.dashboard_service",
    "DEFAULT_FORECAST_WINDOW_DAYS": "src.ui.dashboard_service",
    "DEFAULT_HISTORY_WINDOW_DAYS": "src.ui.dashboard_service",
    "DEFAULT_OVERVIEW_LOOKBACK_DAYS": "src.ui.dashboard_service",
    "DEFAULT_WATCHLIST_PAIRS": "src.ui.dashboard_service",
    "ECB_DATA_SOURCE_LABEL": "src.ui.dashboard_service",
    "MAX_UI_FORECAST_HORIZON": "src.ui.dashboard_service",
    "TOP_NAV_SECTIONS": "src.ui.views",
    "CurrencyCatalog": "src.ui.dashboard_service",
    "CurrencyDashboardService": "src.ui.dashboard_service",
    "CurrencyInsightsSummary": "src.ui.dashboard_service",
    "DashboardCallbacks": "src.ui.views",
    "ForecastDashboardBundle": "src.ui.dashboard_service",
    "ForecastStepPoint": "src.ui.dashboard_service",
    "HistoricalAnalysisResult": "src.ui.dashboard_service",
    "HistoricalSummaryStats": "src.ui.dashboard_service",
    "MultiPairComparisonResult": "src.ui.dashboard_service",
    "PairOverviewSnapshot": "src.ui.dashboard_service",
    "ResearchExperimentBenchmarks": "src.ui.dashboard_service",
    "WatchlistItem": "src.ui.dashboard_service",
    "build_actual_vs_predicted_rows": "src.ui.charts",
    "build_actual_vs_predicted_vega_spec": "src.ui.charts",
    "build_comparison_table_rows": "src.ui.charts",
    "build_currency_insights": "src.ui.dashboard_service",
    "build_forecast_chart_rows": "src.ui.charts",
    "build_forecast_vega_spec": "src.ui.charts",
    "build_historical_chart_rows": "src.ui.charts",
    "build_historical_table_rows": "src.ui.charts",
    "build_historical_vega_spec": "src.ui.charts",
    "build_mae_bar_vega_spec": "src.ui.charts",
    "build_multi_pair_chart_rows": "src.ui.charts",
    "build_multi_pair_vega_spec": "src.ui.charts",
    "build_watchlist_table_rows": "src.ui.charts",
    "compute_axis_rate_format": "src.ui.charts",
    "compute_historical_summary": "src.ui.dashboard_service",
    "compute_multi_pair_summary_rows": "src.ui.dashboard_service",
    "format_pair_convention": "src.ui.theme",
    "format_rate": "src.ui.theme",
    "format_signed_rate": "src.ui.theme",
    "get_terminal_css": "src.ui.theme",
    "load_research_benchmarks": "src.ui.dashboard_service",
    "render_badge_html": "src.ui.theme",
    "render_forecast_lab_workspace": "src.ui.views",
    "render_market_analytics_workspace": "src.ui.views",
    "render_overview_workspace": "src.ui.views",
    "render_research_centre_workspace": "src.ui.views",
    "render_terminal_header": "src.ui.views",
}

__all__ = [
    "CORE_COMPARISON_PAIRS",
    "DEFAULT_FORECAST_WINDOW_DAYS",
    "DEFAULT_HISTORY_WINDOW_DAYS",
    "DEFAULT_OVERVIEW_LOOKBACK_DAYS",
    "DEFAULT_WATCHLIST_PAIRS",
    "ECB_DATA_SOURCE_LABEL",
    "MAX_UI_FORECAST_HORIZON",
    "TOP_NAV_SECTIONS",
    "CurrencyCatalog",
    "CurrencyDashboardService",
    "CurrencyInsightsSummary",
    "DashboardCallbacks",
    "ForecastDashboardBundle",
    "ForecastStepPoint",
    "HistoricalAnalysisResult",
    "HistoricalSummaryStats",
    "MultiPairComparisonResult",
    "PairOverviewSnapshot",
    "ResearchExperimentBenchmarks",
    "WatchlistItem",
    "build_actual_vs_predicted_rows",
    "build_actual_vs_predicted_vega_spec",
    "build_comparison_table_rows",
    "build_currency_insights",
    "build_forecast_chart_rows",
    "build_forecast_vega_spec",
    "build_historical_chart_rows",
    "build_historical_table_rows",
    "build_historical_vega_spec",
    "build_mae_bar_vega_spec",
    "build_multi_pair_chart_rows",
    "build_multi_pair_vega_spec",
    "build_watchlist_table_rows",
    "compute_axis_rate_format",
    "compute_historical_summary",
    "compute_multi_pair_summary_rows",
    "format_pair_convention",
    "format_rate",
    "format_signed_rate",
    "get_terminal_css",
    "load_research_benchmarks",
    "render_badge_html",
    "render_forecast_lab_workspace",
    "render_market_analytics_workspace",
    "render_overview_workspace",
    "render_research_centre_workspace",
    "render_terminal_header",
]


def __getattr__(name: str) -> Any:
    """Lazily resolve UI exports so non-view imports do not eagerly load Streamlit."""
    module_path = _EXPORT_MAP.get(name)
    if module_path is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module = importlib.import_module(module_path)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Return sorted list of all public exports in the UI package."""
    return sorted(__all__)
