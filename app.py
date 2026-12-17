"""Currency Intelligence Agent — Streamlit Analytics & Forecasting Dashboard.

Presents live ECB reference rate overviews, currency conversion, historical
exchange-rate analysis, walk-forward forecasting anchored on PersistenceForecaster,
and empirical model performance benchmarks backed by `src/`.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import Any

import pandas as pd
import streamlit as st

from src.api.frankfurter import (
    FrankfurterAPIError,
    FrankfurterConnectionError,
    FrankfurterError,
    FrankfurterResponseError,
    InvalidCurrencyError,
    InvalidDateRangeError,
    UnsupportedCurrencyError,
)
from src.core.config import DEFAULT_BASE_CURRENCY, DEFAULT_TARGET_CURRENCY
from src.core.forecasting import ForecastingError, InsufficientObservationsError
from src.core.history import EmptyHistoricalDataError, HistoricalDataError
from src.ml.walk_forward import DEFAULT_MIN_WALK_FORWARD_TRAIN_SIZE
from src.ui import (
    DEFAULT_FORECAST_WINDOW_DAYS,
    DEFAULT_HISTORY_WINDOW_DAYS,
    ECB_DATA_SOURCE_LABEL,
    MAX_UI_FORECAST_HORIZON,
    CurrencyCatalog,
    CurrencyDashboardService,
    ForecastDashboardBundle,
    HistoricalAnalysisResult,
    PairOverviewSnapshot,
    ResearchExperimentBenchmarks,
    build_comparison_table_rows,
    build_forecast_chart_rows,
    build_forecast_vega_spec,
    build_historical_chart_rows,
    build_historical_table_rows,
    build_historical_vega_spec,
    build_mae_bar_vega_spec,
    load_research_benchmarks,
)

SECTIONS: tuple[str, ...] = (
    "Overview",
    "Currency Converter",
    "Historical Analysis",
    "Forecasting",
    "Model Performance",
)


@st.cache_resource
def get_dashboard_service() -> CurrencyDashboardService:
    """Create and reuse a single backend coordinator instance per Streamlit runtime."""
    return CurrencyDashboardService()


@st.cache_data(ttl=3600, show_spinner=False)
def _load_catalog_cached() -> CurrencyCatalog:
    """Fetch and cache the ordered currency catalog."""
    return get_dashboard_service().load_currency_catalog()


@st.cache_data(ttl=900, show_spinner=False)
def _load_overview_cached(
    source_currency: str,
    target_currency: str,
    reference_date: date,
) -> PairOverviewSnapshot:
    """Fetch and cache latest observation metadata for a currency pair."""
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
    """Fetch and cache historical series and descriptive statistics."""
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
    """Run and cache walk-forward comparison and next-step forecast bundle."""
    return get_dashboard_service().generate_forecast(
        source_currency=source_currency,
        target_currency=target_currency,
        start_date=start_date,
        end_date=end_date,
        horizon=horizon,
        min_train_size=min_train_size,
        use_walk_forward_best=use_walk_forward_best,
    )


@st.cache_data(ttl=3600, show_spinner=False)
def _load_benchmarks_cached() -> ResearchExperimentBenchmarks:
    """Load saved Phase 2G-2K evaluation CSV datasets."""
    return load_research_benchmarks()


def _format_rate(rate: float) -> str:
    """Format FX rates with precision appropriate to their magnitude."""
    return f"{rate:,.4f}" if rate >= 1.0 else f"{rate:,.6f}"


def _format_signed_rate(value: float) -> str:
    """Format signed deltas consistently with rate precision."""
    return f"{value:+,.4f}" if abs(value) >= 1.0 else f"{value:+,.6f}"


def _render_domain_error(exc: Exception) -> None:
    """Display an informative, non-technical error banner for known backend errors."""
    if isinstance(exc, EmptyHistoricalDataError):
        st.warning(
            f"No European Central Bank observations were available for this selection: {exc} "
            "Try widening the date range to cover ECB bank working days."
        )
    elif isinstance(exc, InsufficientObservationsError):
        st.warning(
            f"Insufficient historical observations for walk-forward validation: {exc} "
            "Increase the date window or reduce the minimum initial training size."
        )
    elif isinstance(exc, (InvalidDateRangeError, InvalidCurrencyError, UnsupportedCurrencyError, ValueError)):
        st.error(f"Invalid request parameters: {exc}")
    elif isinstance(exc, (FrankfurterConnectionError, FrankfurterAPIError, FrankfurterResponseError, FrankfurterError)):
        st.error(
            f"Could not retrieve reference exchange rates from Frankfurter API: {exc}. "
            "Please verify connectivity or retry shortly."
        )
    elif isinstance(exc, (ForecastingError, HistoricalDataError)):
        st.error(f"Analytics error: {exc}")
    else:
        st.error(f"Unexpected error: {exc}")


def _init_session_state(catalog: CurrencyCatalog) -> None:
    """Initialize currency pair and conversion history keys in Streamlit session state."""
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


def _swap_currencies() -> None:
    """Swap active base and target currencies across session state."""
    current_base = st.session_state.base_currency
    current_target = st.session_state.target_currency
    st.session_state.base_currency = current_target
    st.session_state.target_currency = current_base


def _sync_pair_from_widgets(base_key: str, target_key: str) -> None:
    """Synchronize canonical session pair when inline section selectors change."""
    st.session_state.base_currency = st.session_state[base_key]
    st.session_state.target_currency = st.session_state[target_key]


def _render_sidebar(catalog: CurrencyCatalog) -> str:
    """Render sidebar navigation, shared currency controls, and transparency notice."""
    with st.sidebar:
        st.markdown("## Currency Intelligence")
        st.caption("ECB Reference Rate Analytics & ML Benchmarking")

        selected_section = st.radio(
            "Navigation",
            options=SECTIONS,
            index=0,
            key="nav_section",
        )

        st.divider()
        st.markdown("### Active Currency Pair")

        codes = list(catalog.codes)
        st.session_state["sidebar_base_select"] = st.session_state.base_currency
        st.session_state["sidebar_target_select"] = st.session_state.target_currency

        st.selectbox(
            "Base Currency",
            options=codes,
            key="sidebar_base_select",
            format_func=lambda code: (
                f"{code} — {catalog.names[code]}"
                if code in catalog.names and catalog.names[code] != code
                else code
            ),
            on_change=_sync_pair_from_widgets,
            args=("sidebar_base_select", "sidebar_target_select"),
        )
        st.selectbox(
            "Target Currency",
            options=codes,
            key="sidebar_target_select",
            format_func=lambda code: (
                f"{code} — {catalog.names[code]}"
                if code in catalog.names and catalog.names[code] != code
                else code
            ),
            on_change=_sync_pair_from_widgets,
            args=("sidebar_base_select", "sidebar_target_select"),
        )
        st.button("Swap Currencies", on_click=_swap_currencies, width="stretch")

        st.divider()
        st.markdown("### Data & Model Policy")
        st.info(
            "**Source:** Frankfurter API (`api.frankfurter.dev/v1`), publishing daily "
            "European Central Bank (ECB) reference rates (~16:00 CET on ECB working days).\n\n"
            "**Production Default:** `PersistenceForecaster` (random-walk baseline)."
        )

    return selected_section


def _render_pair_header_selectors(
    catalog: CurrencyCatalog,
    key_prefix: str,
) -> tuple[str, str]:
    """Render synchronized inline currency selectors for a section."""
    codes = list(catalog.codes)
    base_key = f"{key_prefix}_base_inline"
    target_key = f"{key_prefix}_target_inline"
    st.session_state[base_key] = st.session_state.base_currency
    st.session_state[target_key] = st.session_state.target_currency

    col_base, col_target, col_swap = st.columns([4, 4, 2], vertical_alignment="bottom")
    with col_base:
        base_code = st.selectbox(
            "Base Currency",
            options=codes,
            key=base_key,
            format_func=lambda code: (
                f"{code} ({catalog.names[code]})"
                if code in catalog.names and catalog.names[code] != code
                else code
            ),
            on_change=_sync_pair_from_widgets,
            args=(base_key, target_key),
        )
    with col_target:
        target_code = st.selectbox(
            "Target Currency",
            options=codes,
            key=target_key,
            format_func=lambda code: (
                f"{code} ({catalog.names[code]})"
                if code in catalog.names and catalog.names[code] != code
                else code
            ),
            on_change=_sync_pair_from_widgets,
            args=(base_key, target_key),
        )
    with col_swap:
        st.button(
            "Swap",
            key=f"{key_prefix}_swap_btn",
            on_click=_swap_currencies,
            width="stretch",
        )

    return str(base_code), str(target_code)


def _render_overview_section(catalog: CurrencyCatalog) -> None:
    """Render Section 1: Overview."""
    st.header("Overview")
    st.markdown(
        "Portfolio-grade currency conversion, ECB reference-rate trend analysis, "
        "and walk-forward time-series forecasting backed by empirical validation."
    )

    source = st.session_state.base_currency
    target = st.session_state.target_currency
    today_utc = datetime.now(UTC).date()

    with st.spinner("Loading latest ECB reference rate snapshot..."):
        try:
            snapshot = _load_overview_cached(source, target, today_utc)
        except Exception as exc:  # noqa: BLE001
            _render_domain_error(exc)
            return

    source_name = catalog.names.get(source, source)
    target_name = catalog.names.get(target, target)

    kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)
    with kpi_col1:
        st.metric(
            label="Selected Currency Pair",
            value=f"{snapshot.source_currency} / {snapshot.target_currency}",
            delta=f"{source_name} -> {target_name}" if source_name != source else "ISO Pair",
            delta_color="off",
            border=True,
        )
    with kpi_col2:
        delta_str = (
            f"{_format_signed_rate(snapshot.rate_change)} ({snapshot.rate_pct_change:+.2f}%)"
            if snapshot.rate_change is not None and snapshot.rate_pct_change is not None and not snapshot.is_identity_pair
            else "Identity parity"
            if snapshot.is_identity_pair
            else "Latest fixing"
        )
        st.metric(
            label=f"Latest Reference Rate (1 {snapshot.source_currency})",
            value=f"{_format_rate(snapshot.latest_rate)} {snapshot.target_currency}",
            delta=delta_str,
            border=True,
        )
    with kpi_col3:
        last_date_str = (
            snapshot.last_observation_date.isoformat()
            if snapshot.last_observation_date is not None
            else "N/A (Same Currency)"
        )
        st.metric(
            label="Last Available Data Date",
            value=last_date_str,
            delta="ECB bank working day",
            delta_color="off",
            border=True,
        )
    with kpi_col4:
        st.metric(
            label="Production Forecast Model",
            value="PersistenceForecaster",
            delta="Validated random-walk baseline",
            delta_color="off",
            border=True,
        )

    st.markdown("")
    info_col, scope_col = st.columns(2)
    with info_col:
        st.subheader("Data Source Transparency")
        st.markdown(
            f"- **Provider:** {snapshot.data_source}\n"
            "- **Endpoint:** `https://api.frankfurter.dev/v1`\n"
            "- **Publication Cadence:** Daily ECB reference rates updated around 16:00 CET "
            "on TARGET2 working days; weekends and bank holidays have no publications and are never fabricated.\n"
            "- **Usage Scope:** Informational reference rates, **not** live executable bid/ask trading quotes."
        )
    with scope_col:
        st.subheader("Dashboard Modules")
        st.markdown(
            "- **Currency Converter:** Precision spot reference conversion powered by `CurrencyConverter`.\n"
            "- **Historical Analysis:** Boundary-hardened time series with interactive trend charts & summary metrics.\n"
            "- **Forecasting:** Out-of-sample walk-forward comparison across 4 models anchored on `PersistenceForecaster`.\n"
            "- **Model Performance:** Transparent Phase 2G, 2I, and 2K evaluation metrics & methodology."
        )


def _render_converter_section(catalog: CurrencyCatalog) -> None:
    """Render Section 2: Currency Converter."""
    st.header("Currency Converter")
    st.caption("Converts amounts using latest European Central Bank reference rates via `CurrencyConverter`.")

    source, target = _render_pair_header_selectors(catalog, key_prefix="converter")

    amount = st.number_input(
        "Amount to Convert",
        min_value=0.0,
        value=100.0,
        step=10.0,
        format="%.2f",
        key="converter_amount_input",
    )

    with st.spinner("Retrieving exchange rate and computing conversion..."):
        try:
            result = get_dashboard_service().convert_amount(
                amount=float(amount),
                source_currency=source,
                target_currency=target,
            )
        except Exception as exc:  # noqa: BLE001
            _render_domain_error(exc)
            return

    res_col1, res_col2, res_col3 = st.columns(3)
    with res_col1:
        st.metric(
            label="Converted Amount",
            value=f"{result.converted_amount:,.4f} {result.target_currency}",
            border=True,
        )
    with res_col2:
        st.metric(
            label=f"Exchange Rate (1 {result.source_currency})",
            value=f"{_format_rate(result.exchange_rate)} {result.target_currency}",
            border=True,
        )
    with res_col3:
        inverse_rate = 1.0 / result.exchange_rate
        st.metric(
            label=f"Inverse Rate (1 {result.target_currency})",
            value=f"{_format_rate(inverse_rate)} {result.source_currency}",
            border=True,
        )

    st.success(
        f"**Conversion Result:** `{result.original_amount:,.2f} {result.source_currency}` = "
        f"`{result.converted_amount:,.4f} {result.target_currency}` "
        f"(Reference rate: `1 {result.source_currency} = {_format_rate(result.exchange_rate)} {result.target_currency}`)"
    )

    if st.button("Save Conversion to Session History", key="save_conversion_btn"):
        entry = {
            "Timestamp (UTC)": datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S"),
            "Pair": f"{result.source_currency}/{result.target_currency}",
            "Input Amount": round(result.original_amount, 2),
            "Exchange Rate": round(result.exchange_rate, 6),
            "Converted Amount": round(result.converted_amount, 4),
        }
        st.session_state.conversion_history.append(entry)

    st.subheader("Recent Session Conversions")
    history_rows: list[dict[str, Any]] = st.session_state.conversion_history
    if history_rows:
        st.dataframe(pd.DataFrame(reversed(history_rows[-10:])), width="stretch", hide_index=True)
    else:
        st.info("No conversions saved in this session yet. Click **Save Conversion to Session History** above to log one.")


def _render_historical_section(catalog: CurrencyCatalog) -> None:
    """Render Section 3: Historical Analysis."""
    st.header("Historical Exchange-Rate Analysis")
    st.caption(
        "Retrieves strictly in-range ECB observations via `HistoricalRateService`. "
        "Weekends and bank holidays are omitted authentically without interpolation."
    )

    source, target = _render_pair_header_selectors(catalog, key_prefix="history")

    today_utc = datetime.now(UTC).date()
    default_start = today_utc - timedelta(days=DEFAULT_HISTORY_WINDOW_DAYS)

    date_col1, date_col2 = st.columns(2)
    with date_col1:
        start_dt = st.date_input(
            "Start Date",
            value=default_start,
            max_value=today_utc,
            key="history_start_date",
        )
    with date_col2:
        end_dt = st.date_input(
            "End Date",
            value=today_utc,
            max_value=today_utc,
            key="history_end_date",
        )

    if source == target:
        st.info("Select two distinct currencies (`Base` != `Target`) to inspect historical rate movements.")
        return

    with st.spinner("Fetching historical ECB observations..."):
        try:
            analysis = _load_historical_cached(source, target, start_dt, end_dt)
        except Exception as exc:  # noqa: BLE001
            _render_domain_error(exc)
            return

    stats = analysis.stats
    pair_display = f"{analysis.series.source_currency}/{analysis.series.target_currency}"

    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.metric(
            label="Latest Rate",
            value=_format_rate(stats.latest_rate),
            delta=stats.end_date.isoformat(),
            delta_color="off",
            border=True,
        )
    with m2:
        st.metric(
            label="Period Change",
            value=f"{stats.period_pct_change:+.2f}%",
            delta=_format_signed_rate(stats.period_change),
            border=True,
        )
    with m3:
        st.metric(
            label="Minimum Rate",
            value=_format_rate(stats.min_rate),
            delta=stats.min_date.isoformat(),
            delta_color="off",
            border=True,
        )
    with m4:
        st.metric(
            label="Maximum Rate",
            value=_format_rate(stats.max_rate),
            delta=stats.max_date.isoformat(),
            delta_color="off",
            border=True,
        )
    with m5:
        st.metric(
            label="Average Rate",
            value=_format_rate(stats.mean_rate),
            delta=f"{stats.observations_count} ECB obs",
            delta_color="off",
            border=True,
        )

    chart_rows = build_historical_chart_rows(analysis.series, average_rate=stats.mean_rate)
    chart_spec = build_historical_vega_spec(
        pair_label=pair_display,
        min_rate=stats.min_rate,
        max_rate=stats.max_rate,
    )
    st.vega_lite_chart(pd.DataFrame(chart_rows), chart_spec, width="stretch")

    st.subheader(f"Historical Observations ({pair_display})")
    table_rows = build_historical_table_rows(analysis.series)
    history_df = pd.DataFrame(table_rows)
    st.dataframe(history_df, width="stretch", hide_index=True, height=320)

    csv_bytes = history_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"Download {analysis.series.source_currency}_{analysis.series.target_currency} CSV",
        data=csv_bytes,
        file_name=f"{analysis.series.source_currency}_{analysis.series.target_currency}_{stats.start_date}_{stats.end_date}.csv",
        mime="text/csv",
        key=f"download_{pair_display}",
    )


def _render_forecasting_section(catalog: CurrencyCatalog) -> None:
    """Render Section 4: Forecasting."""
    st.header("Exchange-Rate Forecasting")
    st.caption(
        "Generates out-of-sample forecasts through `ForecastingService`. "
        "Production default is **PersistenceForecaster**, benchmarked via expanding-window walk-forward validation."
    )

    source, target = _render_pair_header_selectors(catalog, key_prefix="forecast")

    today_utc = datetime.now(UTC).date()
    default_start = today_utc - timedelta(days=DEFAULT_FORECAST_WINDOW_DAYS)

    ctrl1, ctrl2, ctrl3 = st.columns(3)
    with ctrl1:
        start_dt = st.date_input(
            "Training / Benchmark Start Date",
            value=default_start,
            max_value=today_utc,
            key="forecast_start_date",
        )
    with ctrl2:
        end_dt = st.date_input(
            "Forecast Origin End Date",
            value=today_utc,
            max_value=today_utc,
            key="forecast_end_date",
        )
    with ctrl3:
        horizon = st.slider(
            "Forecast Horizon (Next ECB Observations)",
            min_value=1,
            max_value=MAX_UI_FORECAST_HORIZON,
            value=1,
            step=1,
            key="forecast_horizon_slider",
        )

    adv_col1, adv_col2 = st.columns([1, 2])
    with adv_col1:
        min_train_size = st.number_input(
            "Min Initial Training Window",
            min_value=4,
            max_value=120,
            value=DEFAULT_MIN_WALK_FORWARD_TRAIN_SIZE,
            step=1,
            key="forecast_min_train_size",
        )
    with adv_col2:
        use_walk_forward_best = st.checkbox(
            "Experimental: Allow Walk-Forward Winner Override (default keeps PersistenceForecaster)",
            value=False,
            key="forecast_use_wf_best",
        )

    if source == target:
        st.info("Select two distinct currencies (`Base` != `Target`) to run forecasting and walk-forward comparison.")
        return

    with st.spinner("Running chronological walk-forward validation and fitting final model..."):
        try:
            bundle = _generate_forecast_cached(
                source_currency=source,
                target_currency=target,
                start_date=start_dt,
                end_date=end_dt,
                horizon=int(horizon),
                min_train_size=int(min_train_size),
                use_walk_forward_best=bool(use_walk_forward_best),
            )
            historical_analysis = _load_historical_cached(source, target, start_dt, end_dt)
        except Exception as exc:  # noqa: BLE001
            _render_domain_error(exc)
            return

    fc = bundle.forecast_result
    pair_label = f"{fc.source_currency}/{fc.target_currency}"

    if fc.warning_message:
        st.warning(fc.warning_message)
    if bundle.strategy_note:
        st.info(bundle.strategy_note)

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.metric(
            label="Active Forecast Model",
            value=fc.selected_model_name,
            delta="Production Default" if fc.selected_model_name == bundle.production_model_name else "Walk-Forward Override",
            delta_color="off",
            border=True,
        )
    with k2:
        st.metric(
            label="Last Historical Rate",
            value=_format_rate(fc.last_observed_rate),
            delta=f"Origin: {fc.last_observation_date.isoformat()}",
            delta_color="off",
            border=True,
        )
    with k3:
        st.metric(
            label="Next Observation Forecast (+1)",
            value=_format_rate(fc.forecast_rate),
            delta=f"{_format_signed_rate(fc.predicted_change)} ({fc.predicted_pct_change:+.3f}%)",
            border=True,
        )
    with k4:
        st.metric(
            label="Walk-Forward MAE",
            value=f"{fc.walk_forward_mae:.6f}",
            delta=f"{fc.validation_folds_count} folds",
            delta_color="off",
            border=True,
        )
    with k5:
        st.metric(
            label="Walk-Forward RMSE",
            value=f"{fc.walk_forward_rmse:.6f}",
            delta=f"{fc.historical_observations_count} total obs",
            delta_color="off",
            border=True,
        )

    st.caption(
        "**Historical vs Forecast Distinction:** Solid blue points show observed ECB reference rates "
        f"through `{fc.last_observation_date.isoformat()}`. Dashed amber points (`+1` .. `+{len(bundle.horizon_steps)}`) "
        "show model-generated projections for upcoming ECB publication days (`target_date=None` — exact future publication dates "
        "are intentionally left unspecified to avoid fabricating bank holidays or weekends)."
    )

    chart_rows = build_forecast_chart_rows(
        series=historical_analysis.series,
        horizon_steps=bundle.horizon_steps,
        tail_points=30,
    )
    chart_spec = build_forecast_vega_spec(
        pair_label=pair_label,
        model_name=fc.selected_model_name,
        rows=chart_rows,
    )
    st.vega_lite_chart(pd.DataFrame(chart_rows), chart_spec, width="stretch")

    tbl_col, bench_col = st.columns([1, 1])
    with tbl_col:
        st.subheader("Forecast Result Table")
        step_table = [
            {
                "Step": step.label,
                "Target Publication Date": "Next ECB Working Day (Unknown)",
                "Predicted Rate": round(step.predicted_rate, 6),
                "Change vs Origin": round(step.delta_from_last, 6),
                "Change (%)": round(step.pct_from_last, 4),
                "Model": step.model_name,
            }
            for step in bundle.horizon_steps
        ]
        st.dataframe(pd.DataFrame(step_table), width="stretch", hide_index=True)

    with bench_col:
        st.subheader("Live Window Walk-Forward Comparison")
        comp_rows = build_comparison_table_rows(
            comparison=bundle.candidate_comparison,
            active_model_name=fc.selected_model_name,
            production_model_name=bundle.production_model_name,
        )
        comp_df = pd.DataFrame(comp_rows)
        st.dataframe(comp_df, width="stretch", hide_index=True)

    st.vega_lite_chart(comp_df, build_mae_bar_vega_spec(pair_label), width="stretch")

    with st.expander("Methodology: How This Forecast Is Generated"):
        st.markdown(
            "1. **Chronological Data Preparation:** Observed daily ECB rates from Frankfurter are ordered strictly chronologically without shuffling or weekend interpolation.\n"
            "2. **Expanding-Window Walk-Forward Benchmark (`horizon=1`):** All four candidate models (`PersistenceForecaster`, `MeanForecaster`, `LinearRegressionForecaster`, and `RidgeRegressionForecaster`) are refitted from scratch at every historical origin `t` using only observations prior to `t`.\n"
            "3. **Leakage-Safe Feature Scaling:** For regression models, `StandardScaler` fits strictly inside each training fold and during final origin refitting (`build_feature_dataset` + `build_next_step_features`).\n"
            "4. **Production Policy:** Unless overridden manually above, `PersistenceForecaster` (`y_hat_{T+k} = y_T`) generates the production forecast because controlled empirical testing (Phases 2G–2K) found that regression alternatives failed to deliver consistent out-of-sample gains."
        )


def _render_model_performance_section() -> None:
    """Render Section 5: Model Performance."""
    st.header("Model Performance & Research Evidence")
    st.markdown(
        "Summary of controlled historical experiments across **EUR/USD**, **USD/INR**, and **GBP/USD** "
        "(2023-01-02 to 2026-11-27 ECB observations) explaining why **`PersistenceForecaster`** "
        "remains the production default."
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric(
            label="Baseline Model",
            value="PersistenceForecaster",
            delta="y_hat(t+1) = y(t)",
            delta_color="off",
            border=True,
        )
    with c2:
        st.metric(
            label="Phase 2G Benchmark",
            value="989 Folds / Pair",
            delta="Persistence won 3/3 pairs",
            delta_color="off",
            border=True,
        )
    with c3:
        st.metric(
            label="Phase 2I Untouched Test",
            value="150 Folds / Pair",
            delta="70% / 15% / 15% chronological split",
            delta_color="off",
            border=True,
        )
    with c4:
        st.metric(
            label="Phase 2K Candidate Suite",
            value="23 Models Tested",
            delta="0/3 pairs beat threshold",
            delta_color="off",
            border=True,
        )

    exp_col1, exp_col2 = st.columns(2)
    with exp_col1:
        st.subheader("Why Persistence Remains Default")
        st.markdown(
            "- **Phase 2G (989 Expanding Folds):** `PersistenceForecaster` achieved lower walk-forward MAE and RMSE than `MeanForecaster`, `LinearRegressionForecaster`, and `RidgeRegressionForecaster` across all three tested pairs (`EUR/USD`, `USD/INR`, `GBP/USD`). Regression MAE trailed Persistence by `-1.45%` to `-4.38%`.\n"
            "- **Phase 2I (Untouched Final 15% Test):** `EUR/USD` favored Persistence outright. For `USD/INR`, Ridge won validation (`+0.31%` MAE) but degraded by `-3.12%` MAE on final test. On `GBP/USD`, Ridge improved MAE by only `+0.96%` with virtually zero RMSE change (`+0.0005%`).\n"
            "- **Phase 2K (Return-Space & Cross-Pair ML):** Testing 23 return-space baselines, univariate lag/volatility regressors, and G10 cross-pair Ridge models against pre-committed criteria (`>= +2.0%` MAE AND `>= +0.5%` RMSE on `>= 2/3` pairs with statistical significance) yielded **0/3 passing pairs** (`p > 0.05` on Diebold-Mariano / Clark-West diagnostics)."
        )
    with exp_col2:
        st.subheader("Evaluation Methodology & Limitations")
        st.markdown(
            "- **Methodology:** Expanding-window walk-forward validation (`min_train_size=10`, `step_size=1`, `horizon=1`) followed by strict three-way chronological partitioning (`70%` train / `15%` validation / `15%` untouched test) and Diebold-Mariano / Clark-West statistical tests.\n"
            "- **Martingale Behavior:** Daily major FX spot movements closely resemble random-walk behavior over short windows, limiting univariate linear predictability.\n"
            "- **In-Window Winner's Curse:** Metrics computed across the same walk-forward window used for model selection help compare candidates but are not unbiased guarantees of future performance.\n"
            "- **Scope:** Projections reflect statistical reference baselines rather than trading signals or macroeconomic forecasts."
        )

    benchmarks = _load_benchmarks_cached()
    st.subheader("Recorded Experimental Comparison Tables")
    if not benchmarks.experiments_available:
        st.info(
            "Saved benchmark CSV files (`experiments/phase_2g_model_comparison.csv`, "
            "`phase_2i_model_comparison.csv`, `phase_2k_model_comparison.csv`) were not found on disk."
        )
        return

    tab_2g, tab_2i, tab_2k = st.tabs(
        [
            "Phase 2G: Expanding Walk-Forward (12 Rows)",
            "Phase 2I: 70/15/15 Validation & Untouched Test (12 Rows)",
            "Phase 2K: 23 Return & Cross-Pair Models (69 Rows)",
        ]
    )
    with tab_2g:
        if benchmarks.phase_2g_rows:
            st.dataframe(pd.DataFrame(benchmarks.phase_2g_rows), width="stretch", hide_index=True)
        else:
            st.info("Phase 2G benchmark CSV not available.")
    with tab_2i:
        if benchmarks.phase_2i_rows:
            st.dataframe(pd.DataFrame(benchmarks.phase_2i_rows), width="stretch", hide_index=True)
        else:
            st.info("Phase 2I benchmark CSV not available.")
    with tab_2k:
        if benchmarks.phase_2k_rows:
            st.dataframe(pd.DataFrame(benchmarks.phase_2k_rows), width="stretch", hide_index=True)
        else:
            st.info("Phase 2K benchmark CSV not available.")


def main() -> None:
    """Configure Streamlit page and route active dashboard section."""
    st.set_page_config(
        page_title="Currency Intelligence Agent",
        page_icon="💱",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("Currency Intelligence Agent")
    st.caption(
        f"Data Source: {ECB_DATA_SOURCE_LABEL} • Chronological Walk-Forward Benchmarking • Reference Rates Only"
    )

    catalog = _load_catalog_cached()
    if catalog.warning_message:
        st.warning(catalog.warning_message)

    _init_session_state(catalog)
    active_section = _render_sidebar(catalog)

    if active_section == "Overview":
        _render_overview_section(catalog)
    elif active_section == "Currency Converter":
        _render_converter_section(catalog)
    elif active_section == "Historical Analysis":
        _render_historical_section(catalog)
    elif active_section == "Forecasting":
        _render_forecasting_section(catalog)
    else:
        _render_model_performance_section()


if __name__ == "__main__":
    main()
