"""CURRENCY INTELLIGENCE — Streamlit Financial Analytics Terminal Entrypoint.

Maintains thin caching wrappers, session initialization, and top-level routing
into modular terminal workspaces implemented under `src/ui/`.
"""

from __future__ import annotations

from datetime import date

import streamlit as st

from src.core.config import DEFAULT_BASE_CURRENCY, DEFAULT_TARGET_CURRENCY
from src.core.converter import ConversionResult
from src.ui import (
    DEFAULT_WATCHLIST_PAIRS,
    TOP_NAV_SECTIONS,
    CurrencyCatalog,
    CurrencyDashboardService,
    DashboardCallbacks,
    ForecastDashboardBundle,
    HistoricalAnalysisResult,
    MultiPairComparisonResult,
    PairOverviewSnapshot,
    ResearchExperimentBenchmarks,
    WatchlistItem,
    get_terminal_css,
    load_research_benchmarks,
    render_forecast_lab_workspace,
    render_market_analytics_workspace,
    render_overview_workspace,
    render_research_centre_workspace,
    render_terminal_header,
)

SECTIONS: tuple[str, ...] = TOP_NAV_SECTIONS


@st.cache_resource
def get_dashboard_service() -> CurrencyDashboardService:
    """Create and reuse a single backend coordinator instance per Streamlit runtime."""
    return CurrencyDashboardService()


@st.cache_data(ttl=3600, show_spinner=False)
def _load_catalog_cached() -> CurrencyCatalog:
    """Fetch and cache the ordered ECB currency catalog."""
    return get_dashboard_service().load_currency_catalog()


@st.cache_data(ttl=900, show_spinner=False)
def _load_overview_cached(
    source_currency: str,
    target_currency: str,
    reference_date: date,
) -> PairOverviewSnapshot:
    """Fetch and cache latest observation snapshot for a currency pair."""
    return get_dashboard_service().get_pair_overview(
        source_currency=source_currency,
        target_currency=target_currency,
        reference_date=reference_date,
    )


@st.cache_data(ttl=900, show_spinner=False)
def _load_historical_cached(
    source_currency: str,
    target_currency: str,
    start_date: date,
    end_date: date,
) -> HistoricalAnalysisResult:
    """Fetch and cache historical series and descriptive summary statistics."""
    return get_dashboard_service().get_historical_analysis(
        source_currency=source_currency,
        target_currency=target_currency,
        start_date=start_date,
        end_date=end_date,
    )


@st.cache_data(ttl=900, show_spinner=False)
def _generate_forecast_cached(
    source_currency: str,
    target_currency: str,
    start_date: date,
    end_date: date,
    horizon: int,
    min_train_size: int,
    use_walk_forward_best: bool,
) -> ForecastDashboardBundle:
    """Run and cache walk-forward comparison and forecast bundle."""
    return get_dashboard_service().generate_forecast(
        source_currency=source_currency,
        target_currency=target_currency,
        start_date=start_date,
        end_date=end_date,
        horizon=horizon,
        min_train_size=min_train_size,
        use_walk_forward_best=use_walk_forward_best,
    )


@st.cache_data(ttl=900, show_spinner=False)
def _load_watchlist_cached(reference_date: date) -> tuple[WatchlistItem, ...]:
    """Fetch and cache multi-pair watchlist entries."""
    return get_dashboard_service().get_watchlist(
        pairs=DEFAULT_WATCHLIST_PAIRS,
        reference_date=reference_date,
    )


@st.cache_data(ttl=900, show_spinner=False)
def _load_multi_pair_cached(
    pairs: tuple[tuple[str, str], ...],
    start_date: date,
    end_date: date,
) -> MultiPairComparisonResult:
    """Fetch and cache multi-pair series for cross-pair normalization charts."""
    return get_dashboard_service().get_multi_pair_comparison(
        pairs=pairs,
        start_date=start_date,
        end_date=end_date,
    )


@st.cache_data(ttl=3600, show_spinner=False)
def _load_benchmarks_cached() -> ResearchExperimentBenchmarks:
    """Load and cache Phase 2G-2K research benchmark CSV tables."""
    return load_research_benchmarks()


def _convert_amount(amount: float, source_currency: str, target_currency: str) -> ConversionResult:
    """Execute currency conversion via injected backend service."""
    return get_dashboard_service().convert_amount(
        amount=amount,
        source_currency=source_currency,
        target_currency=target_currency,
    )


def _init_session_state(catalog: CurrencyCatalog) -> None:
    """Initialize canonical currency pair and conversion history session keys."""
    codes = catalog.codes
    if "base_currency" not in st.session_state or st.session_state.base_currency not in codes:
        st.session_state.base_currency = (
            DEFAULT_BASE_CURRENCY if DEFAULT_BASE_CURRENCY in codes else codes[0]
        )
    if "target_currency" not in st.session_state or st.session_state.target_currency not in codes:
        fallback_target = codes[1] if len(codes) > 1 else codes[0]
        st.session_state.target_currency = (
            DEFAULT_TARGET_CURRENCY if DEFAULT_TARGET_CURRENCY in codes else fallback_target
        )
    if "conversion_history" not in st.session_state:
        st.session_state.conversion_history = []


def main() -> None:
    """Configure terminal layout and dispatch selected workspace."""
    st.set_page_config(
        page_title="CURRENCY INTELLIGENCE",
        page_icon="💱",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(get_terminal_css(), unsafe_allow_html=True)

    catalog = _load_catalog_cached()
    if catalog.warning_message:
        st.warning(catalog.warning_message)

    _init_session_state(catalog)
    active_section = render_terminal_header()

    callbacks = DashboardCallbacks(
        convert_amount=_convert_amount,
        load_overview=_load_overview_cached,
        load_historical=_load_historical_cached,
        generate_forecast=_generate_forecast_cached,
        load_watchlist=_load_watchlist_cached,
        load_multi_pair=_load_multi_pair_cached,
        load_benchmarks=_load_benchmarks_cached,
    )

    if active_section == "Overview":
        render_overview_workspace(catalog, callbacks)
    elif active_section == "Market Analytics":
        render_market_analytics_workspace(catalog, callbacks)
    elif active_section == "Forecast Lab":
        render_forecast_lab_workspace(catalog, callbacks)
    else:
        render_research_centre_workspace(callbacks)


if __name__ == "__main__":
    main()
