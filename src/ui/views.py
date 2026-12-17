"""Modular terminal view renderers for Currency Intelligence."""

from __future__ import annotations

import html
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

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
from src.core.converter import ConversionResult
from src.core.forecasting import ForecastingError, InsufficientObservationsError
from src.core.history import EmptyHistoricalDataError, HistoricalDataError
from src.ml.walk_forward import DEFAULT_MIN_WALK_FORWARD_TRAIN_SIZE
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
)
from src.ui.dashboard_service import (
    CORE_COMPARISON_PAIRS,
    DEFAULT_FORECAST_WINDOW_DAYS,
    DEFAULT_HISTORY_WINDOW_DAYS,
    MAX_UI_FORECAST_HORIZON,
    CurrencyCatalog,
    CurrencyInsightsSummary,
    ForecastDashboardBundle,
    HistoricalAnalysisResult,
    MultiPairComparisonResult,
    PairOverviewSnapshot,
    ResearchExperimentBenchmarks,
    WatchlistItem,
    build_currency_insights,
    compute_multi_pair_summary_rows,
)
from src.ui.theme import (
    format_pair_convention,
    format_rate,
    format_signed_rate,
    render_badge_html,
)

TOP_NAV_SECTIONS: tuple[str, ...] = (
    "Overview",
    "Market Analytics",
    "Forecast Lab",
    "Research Centre",
)

WINDOW_PRESET_DAYS: dict[str, int] = {
    "1M": 30,
    "3M": 90,
    "6M": 180,
    "1Y": 365,
}


@dataclass(frozen=True)
class DashboardCallbacks:
    """Injected cached data accessors separating Streamlit caching from view rendering."""

    convert_amount: Callable[[float, str, str], ConversionResult]
    load_overview: Callable[[str, str, date], PairOverviewSnapshot]
    load_historical: Callable[[str, str, date, date], HistoricalAnalysisResult]
    generate_forecast: Callable[[str, str, date, date, int, int, bool], ForecastDashboardBundle]
    load_watchlist: Callable[[date], tuple[WatchlistItem, ...]]
    load_multi_pair: Callable[[tuple[tuple[str, str], ...], date, date], MultiPairComparisonResult]
    load_benchmarks: Callable[[], ResearchExperimentBenchmarks]


def render_domain_error(exc: Exception) -> None:
    """Display an informative message banner for known domain or API errors."""
    if isinstance(exc, EmptyHistoricalDataError):
        st.warning(
            f"No European Central Bank observations found: {exc} "
            "Widen the date range to include ECB bank working days."
        )
    elif isinstance(exc, InsufficientObservationsError):
        st.warning(
            f"Insufficient observations for walk-forward validation: {exc} "
            "Expand the historical window or lower the minimum training window."
        )
    elif isinstance(exc, (InvalidDateRangeError, InvalidCurrencyError, UnsupportedCurrencyError, ValueError)):
        st.error(f"Invalid request parameters: {exc}")
    elif isinstance(exc, (FrankfurterConnectionError, FrankfurterAPIError, FrankfurterResponseError, FrankfurterError)):
        st.error(
            f"Frankfurter API request failed: {exc}. "
            "Verify network connectivity or try again shortly."
        )
    elif isinstance(exc, (ForecastingError, HistoricalDataError)):
        st.error(f"Analytics error: {exc}")
    else:
        st.error(f"Unexpected error: {exc}")


def swap_session_currencies() -> None:
    """Swap canonical base and target currencies in session state."""
    current_base = st.session_state.base_currency
    current_target = st.session_state.target_currency
    st.session_state.base_currency = current_target
    st.session_state.target_currency = current_base


def set_session_pair(base_code: str, target_code: str) -> None:
    """Set canonical base and target currency codes from quick presets."""
    st.session_state.base_currency = base_code
    st.session_state.target_currency = target_code


def _sync_pair_from_widgets(base_key: str, target_key: str) -> None:
    """Synchronize session currency pair when inline selectboxes change."""
    st.session_state.base_currency = st.session_state[base_key]
    st.session_state.target_currency = st.session_state[target_key]


def render_terminal_header() -> str:
    """Render top brand banner and horizontal terminal navigation."""
    st.markdown(
        """
        <div class="ci-topbar">
            <div>
                <div class="ci-brand-title">CURRENCY INTELLIGENCE</div>
                <div class="ci-brand-tagline">Understand currencies. Discover patterns. Forecast with intelligence.</div>
            </div>
            <div>
                <span class="ci-source-pill">ECB Daily Reference Rates &bull; Frankfurter API v1 &bull; Non-Executable</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    selected = st.radio(
        "Workspace Navigation",
        options=TOP_NAV_SECTIONS,
        index=0,
        horizontal=True,
        label_visibility="collapsed",
        key="top_nav",
    )
    return str(selected)


def render_pair_controls(
    catalog: CurrencyCatalog,
    key_prefix: str,
    show_presets: bool = True,
) -> tuple[str, str]:
    """Render synchronized currency pair controls and quick preset buttons."""
    codes = list(catalog.codes)
    base_key = f"{key_prefix}_base_select"
    target_key = f"{key_prefix}_target_select"
    st.session_state[base_key] = st.session_state.base_currency
    st.session_state[target_key] = st.session_state.target_currency

    if show_presets:
        p_col1, p_col2, p_col3, _spacer = st.columns([1.2, 1.2, 1.2, 6.4])
        with p_col1:
            if "EUR" in codes and "USD" in codes:
                st.button(
                    "EUR / USD",
                    key=f"{key_prefix}_preset_eurusd",
                    on_click=set_session_pair,
                    args=("EUR", "USD"),
                    width="stretch",
                )
        with p_col2:
            if "USD" in codes and "INR" in codes:
                st.button(
                    "USD / INR",
                    key=f"{key_prefix}_preset_usdinr",
                    on_click=set_session_pair,
                    args=("USD", "INR"),
                    width="stretch",
                )
        with p_col3:
            if "GBP" in codes and "USD" in codes:
                st.button(
                    "GBP / USD",
                    key=f"{key_prefix}_preset_gbpusd",
                    on_click=set_session_pair,
                    args=("GBP", "USD"),
                    width="stretch",
                )

    c_base, c_target, c_swap = st.columns([4, 4, 2], vertical_alignment="bottom")
    with c_base:
        base_code = st.selectbox(
            "Base Currency (1 Unit)",
            options=codes,
            key=base_key,
            format_func=lambda code: (
                f"{code} — {catalog.names[code]}"
                if code in catalog.names and catalog.names[code] != code
                else code
            ),
            on_change=_sync_pair_from_widgets,
            args=(base_key, target_key),
        )
    with c_target:
        target_code = st.selectbox(
            "Quote Currency (Target)",
            options=codes,
            key=target_key,
            format_func=lambda code: (
                f"{code} — {catalog.names[code]}"
                if code in catalog.names and catalog.names[code] != code
                else code
            ),
            on_change=_sync_pair_from_widgets,
            args=(base_key, target_key),
        )
    with c_swap:
        st.button(
            "Swap Pair",
            key=f"{key_prefix}_swap_btn",
            on_click=swap_session_currencies,
            width="stretch",
            help="Invert Base/Quote pair (e.g., switch between USD/EUR and EUR/USD).",
        )

    return str(base_code), str(target_code)


def _render_insights_panel(
    insights: CurrencyInsightsSummary,
    snapshot: PairOverviewSnapshot,
    window_label: str,
) -> None:
    """Render structured AI Insights panel with explicit observed vs model distinction."""
    pct_class = "ci-pos" if insights.period_pct_change > 0 else "ci-neg" if insights.period_pct_change < 0 else ""
    trend_tone = "positive" if insights.trend_direction == "Upward" else "negative" if insights.trend_direction == "Downward" else "observed"

    observed_badge = render_badge_html("Calculated Observations", "observed")
    forecast_badge = render_badge_html("Model-Generated", "forecast")
    trend_badge = render_badge_html(insights.trend_direction, trend_tone)

    forecast_value_str = (
        f"{format_rate(insights.forecast_next_rate)} {html.escape(snapshot.target_currency)}"
        if insights.forecast_next_rate is not None
        else "Expand window (>=11 obs)"
    )
    mae_str = f"{insights.forecast_mae:.6f}" if insights.forecast_mae is not None else "N/A"
    rmse_str = f"{insights.forecast_rmse:.6f}" if insights.forecast_rmse is not None else "N/A"

    window_range_str = (
        f"{insights.evaluation_start_date.isoformat()} .. {insights.evaluation_end_date.isoformat()}"
        if insights.evaluation_start_date and insights.evaluation_end_date
        else "N/A"
    )
    folds_str = (
        f"{insights.validation_folds_count} folds (min_train={insights.min_train_size})"
        if insights.validation_folds_count is not None
        else "Insufficient window"
    )
    convention_str = format_pair_convention(snapshot.source_currency, snapshot.target_currency)

    panel_html = f"""
    <div class="ci-panel">
        <div class="ci-panel-title">Analytical Insights Panel</div>
        <div style="margin-bottom: 0.6rem;">{observed_badge} {trend_badge}</div>
        <div class="ci-kv-row">
            <span class="ci-kv-label">Selected Pair</span>
            <span class="ci-kv-value">{html.escape(insights.pair_label)} ({html.escape(convention_str)})</span>
        </div>
        <div class="ci-kv-row">
            <span class="ci-kv-label">Trend Direction ({html.escape(window_label)})</span>
            <span class="ci-kv-value {pct_class}">{html.escape(insights.trend_direction)}</span>
        </div>
        <div class="ci-kv-row">
            <span class="ci-kv-label">Period Percentage Change</span>
            <span class="ci-kv-value {pct_class}">{insights.period_pct_change:+.2f}%</span>
        </div>
        <div class="ci-kv-row">
            <span class="ci-kv-label">Daily Return Volatility (ddof=1)</span>
            <span class="ci-kv-value">{insights.daily_volatility_pct:.3f}% ({insights.return_observations_count} returns)</span>
        </div>
        <div class="ci-kv-row">
            <span class="ci-kv-label">Last Observation Date</span>
            <span class="ci-kv-value">{insights.last_observation_date.isoformat()}</span>
        </div>
        <div style="margin: 0.9rem 0 0.5rem 0;">{forecast_badge}</div>
        <div class="ci-kv-row">
            <span class="ci-kv-label">Forecast Model Status</span>
            <span class="ci-kv-value ci-amber">{html.escape(insights.active_model_name)}</span>
        </div>
        <div class="ci-kv-row">
            <span class="ci-kv-label">Next ECB Step (+1) Projection</span>
            <span class="ci-kv-value ci-amber">{forecast_value_str}</span>
        </div>
        <div class="ci-kv-row">
            <span class="ci-kv-label">Walk-Forward Window ({html.escape(window_label)})</span>
            <span class="ci-kv-value">{html.escape(window_range_str)}</span>
        </div>
        <div class="ci-kv-row">
            <span class="ci-kv-label">Walk-Forward Folds</span>
            <span class="ci-kv-value">{html.escape(folds_str)}</span>
        </div>
        <div class="ci-kv-row">
            <span class="ci-kv-label">MAE / RMSE ({html.escape(window_label)} Window)</span>
            <span class="ci-kv-value">{mae_str} / {rmse_str}</span>
        </div>
        <div class="ci-subnote">
            <b>Methodology &amp; Transparency:</b> {html.escape(insights.model_status)}.
            Overview MAE/RMSE reflect this exact <b>{html.escape(window_label)}</b> window ({html.escape(folds_str)});
            <b>Forecast Lab</b> defaults to 180 days so fold counts and error metrics naturally differ across ranges.
            Frankfurter rates represent ECB daily fixings (~16:00 CET), never live quotes or synthetic news.
        </div>
    </div>
    """
    st.markdown(panel_html, unsafe_allow_html=True)


def render_overview_workspace(
    catalog: CurrencyCatalog,
    callbacks: DashboardCallbacks,
) -> None:
    """Render Overview: Main Chart Area, AI Insights Panel, Watchlist, and Quick Converter."""
    source, target = render_pair_controls(catalog, key_prefix="overview", show_presets=True)

    today_utc = datetime.now(UTC).date()
    win_col1, win_col2, win_col3 = st.columns([2.2, 3.9, 3.9])
    with win_col1:
        window_choice = st.selectbox(
            "Lookback Window",
            options=list(WINDOW_PRESET_DAYS.keys()),
            index=1,
            key="overview_window_preset",
        )
    preset_days = WINDOW_PRESET_DAYS[str(window_choice)]
    with win_col2:
        start_dt = st.date_input(
            "Start Date",
            value=today_utc - timedelta(days=preset_days),
            max_value=today_utc,
            key=f"overview_start_{window_choice}",
        )
    with win_col3:
        end_dt = st.date_input(
            "End Date",
            value=today_utc,
            max_value=today_utc,
            key="overview_end_date",
        )

    try:
        snapshot = callbacks.load_overview(source, target, today_utc)
    except Exception as exc:  # noqa: BLE001
        render_domain_error(exc)
        return

    if source == target:
        st.info("Identity currency pair selected (`1.0000`). Select two distinct currencies to view trend charts and forecasting analytics.")
        return

    with st.spinner("Loading historical exchange-rate data and insights..."):
        try:
            analysis = callbacks.load_historical(source, target, start_dt, end_dt)
        except Exception as exc:  # noqa: BLE001
            render_domain_error(exc)
            return

    forecast_bundle: ForecastDashboardBundle | None = None
    try:
        forecast_bundle = callbacks.generate_forecast(
            source,
            target,
            start_dt,
            end_dt,
            1,
            DEFAULT_MIN_WALK_FORWARD_TRAIN_SIZE,
            False,
        )
    except InsufficientObservationsError:
        forecast_bundle = None
    except Exception as exc:  # noqa: BLE001
        render_domain_error(exc)

    stats = analysis.stats
    pair_label = f"{analysis.series.source_currency}/{analysis.series.target_currency}"
    inverse_rate = 1.0 / snapshot.latest_rate

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric(
            label="Selected Currency Pair",
            value=pair_label,
            delta=format_pair_convention(source, target),
            delta_color="off",
            help=f"Base: {catalog.names.get(source, source)} -> Quote: {catalog.names.get(target, target)}. Use Swap Pair to invert.",
        )
    with k2:
        daily_delta = (
            f"{format_signed_rate(snapshot.rate_change)} ({snapshot.rate_pct_change:+.2f}%)"
            if snapshot.rate_change is not None and snapshot.rate_pct_change is not None
            else "Latest ECB fixing"
        )
        st.metric(
            label=f"Latest Rate (1 {source} in {target})",
            value=f"{format_rate(snapshot.latest_rate)} {target}",
            delta=daily_delta,
            help=f"Reciprocal {target}/{source}: 1 {target} = {format_rate(inverse_rate)} {source}",
        )
    with k3:
        st.metric(
            label=f"Period Change ({window_choice})",
            value=f"{stats.period_pct_change:+.2f}%",
            delta=f"{format_signed_rate(stats.period_change)} ({stats.observations_count} ECB obs)",
            help=f"Change from {stats.start_date.isoformat()} ({format_rate(stats.first_rate)}) to {stats.end_date.isoformat()} ({format_rate(stats.latest_rate)}).",
        )
    with k4:
        st.metric(
            label="Production Forecast Model",
            value="PersistenceForecaster",
            delta=f"Origin: {stats.end_date.isoformat()} | Window: {window_choice}",
            delta_color="off",
            help=(
                "Retained as production default per Phase 2G-2K research. "
                "Overview evaluates the active Lookback Window; Forecast Lab defaults to a 180d window."
            ),
        )

    # Split Terminal Workspace: Main Historical Chart + AI Insights Panel
    chart_col, insights_col = st.columns([7, 4], gap="large")
    with chart_col:
        st.subheader(f"Main Exchange-Rate Chart — {pair_label}")
        st.caption(
            f"Observed ECB reference rates ({format_pair_convention(source, target)}) from "
            f"{stats.start_date.isoformat()} to {stats.end_date.isoformat()}; inverse {target}/{source} = "
            f"{format_rate(inverse_rate)} {source}. Dashed green line shows period mean ({format_rate(stats.mean_rate)})."
        )
        chart_rows = build_historical_chart_rows(analysis.series, average_rate=stats.mean_rate)
        chart_spec = build_historical_vega_spec(
            pair_label=f"{pair_label} (1 {source} in {target})",
            min_rate=stats.min_rate,
            max_rate=stats.max_rate,
            height=350,
        )
        st.vega_lite_chart(pd.DataFrame(chart_rows), chart_spec, width="stretch")

        s1, s2, s3 = st.columns(3)
        with s1:
            st.metric("Period Low", format_rate(stats.min_rate), delta=stats.min_date.isoformat(), delta_color="off")
        with s2:
            st.metric("Period Average", format_rate(stats.mean_rate), delta=f"{stats.observations_count} ECB days", delta_color="off")
        with s3:
            st.metric("Period High", format_rate(stats.max_rate), delta=stats.max_date.isoformat(), delta_color="off")

    with insights_col:
        st.subheader("Insights & Status")
        insights = build_currency_insights(analysis, forecast_bundle=forecast_bundle)
        _render_insights_panel(insights, snapshot, window_label=str(window_choice))

    st.divider()

    # Bottom Workspace: Currency Watchlist + Quick Currency Converter
    watch_col, conv_col = st.columns([6.3, 3.7], gap="large")
    with watch_col:
        st.subheader("Currency Watchlist")
        st.caption(
            "Market-standard pairs (BASE/QUOTE = value of 1 Base unit in Quote). "
            "For example, EUR/USD expresses 1 EUR in USD whereas USD/EUR is its reciprocal (1 / rate)."
        )
        watchlist_items = callbacks.load_watchlist(today_utc)
        watchlist_rows = build_watchlist_table_rows(watchlist_items)
        st.dataframe(
            pd.DataFrame(watchlist_rows),
            width="stretch",
            hide_index=True,
            column_config={
                "Currency Pair": st.column_config.TextColumn(width="small"),
                "Latest Rate": st.column_config.NumberColumn(format="%.4f", width="small"),
                "Previous Rate": st.column_config.NumberColumn(format="%.4f", width="small"),
                "Absolute Change": st.column_config.NumberColumn(format="%+.5f", width="small"),
                "Percentage Change (%)": st.column_config.NumberColumn(format="%+.2f%%", width="small"),
                "Observation Date": st.column_config.TextColumn(width="medium"),
            },
        )

    with conv_col:
        st.subheader("Quick Spot Converter")
        st.caption(f"Converting {source} to {target} ({format_pair_convention(source, target)}).")
        amount = st.number_input(
            f"Amount ({source})",
            min_value=0.0,
            value=100.0,
            step=10.0,
            format="%.2f",
            key="overview_quick_amount",
        )
        try:
            conv_res = callbacks.convert_amount(float(amount), source, target)
            inv_conv = 1.0 / conv_res.exchange_rate
            st.metric(
                label=f"Converted Value ({target})",
                value=f"{conv_res.converted_amount:,.4f} {conv_res.target_currency}",
                delta=f"1 {conv_res.source_currency} = {format_rate(conv_res.exchange_rate)} {conv_res.target_currency}",
                delta_color="off",
                help=f"Reciprocal: 1 {conv_res.target_currency} = {format_rate(inv_conv)} {conv_res.source_currency}",
            )
            st.caption(
                f"Reciprocal ({conv_res.target_currency}/{conv_res.source_currency}): "
                f"`1 {conv_res.target_currency} = {format_rate(inv_conv)} {conv_res.source_currency}`"
            )
            if st.button("Log Conversion to Session", key="overview_log_conv_btn", width="stretch"):
                st.session_state.conversion_history.append(
                    {
                        "Timestamp (UTC)": datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S"),
                        "Pair": f"{conv_res.source_currency}/{conv_res.target_currency}",
                        "Input Amount": round(conv_res.original_amount, 2),
                        "Exchange Rate": round(conv_res.exchange_rate, 6),
                        "Converted Amount": round(conv_res.converted_amount, 4),
                    }
                )
                st.success("Saved to session conversion history.")
        except Exception as exc:  # noqa: BLE001
            render_domain_error(exc)


def render_market_analytics_workspace(
    catalog: CurrencyCatalog,
    callbacks: DashboardCallbacks,
) -> None:
    """Render Market Analytics: Multi-Pair Comparison, Historical Analysis, and Converter."""
    st.subheader("Market Analytics — Historical Series, Comparison & Spot Conversion")
    source, target = render_pair_controls(catalog, key_prefix="market", show_presets=True)

    today_utc = datetime.now(UTC).date()
    d_col1, d_col2 = st.columns(2)
    with d_col1:
        start_dt = st.date_input(
            "Start Date",
            value=today_utc - timedelta(days=DEFAULT_HISTORY_WINDOW_DAYS),
            max_value=today_utc,
            key="market_start_date",
        )
    with d_col2:
        end_dt = st.date_input(
            "End Date",
            value=today_utc,
            max_value=today_utc,
            key="market_end_date",
        )

    tab_single, tab_compare, tab_converter = st.tabs(
        ["Single-Pair Deep Dive", "Multi-Pair Comparison (Base=100)", "Currency Converter & Log"]
    )

    with tab_single:
        if source == target:
            st.info("Select two distinct currencies (`Base` != `Target`) to inspect historical trends.")
        else:
            with st.spinner("Fetching historical observations..."):
                try:
                    analysis = callbacks.load_historical(source, target, start_dt, end_dt)
                except Exception as exc:  # noqa: BLE001
                    render_domain_error(exc)
                    analysis = None

            if analysis is not None:
                stats = analysis.stats
                insights = build_currency_insights(analysis)
                pair_display = f"{analysis.series.source_currency}/{analysis.series.target_currency}"

                m1, m2, m3, m4, m5 = st.columns(5)
                with m1:
                    st.metric("Latest Rate", format_rate(stats.latest_rate), delta=stats.end_date.isoformat(), delta_color="off")
                with m2:
                    st.metric("Period Change", f"{stats.period_pct_change:+.2f}%", delta=format_signed_rate(stats.period_change))
                with m3:
                    st.metric("Daily Volatility", f"{insights.daily_volatility_pct:.3f}%", delta=f"{insights.return_observations_count} returns", delta_color="off")
                with m4:
                    st.metric("Min Rate", format_rate(stats.min_rate), delta=stats.min_date.isoformat(), delta_color="off")
                with m5:
                    st.metric("Max Rate", format_rate(stats.max_rate), delta=stats.max_date.isoformat(), delta_color="off")

                chart_rows = build_historical_chart_rows(analysis.series, average_rate=stats.mean_rate)
                st.vega_lite_chart(
                    pd.DataFrame(chart_rows),
                    build_historical_vega_spec(
                        f"{pair_display} (1 {analysis.series.source_currency} in {analysis.series.target_currency})",
                        stats.min_rate,
                        stats.max_rate,
                        height=350,
                    ),
                    width="stretch",
                )

                st.markdown(f"**Observed ECB Reference Table — {pair_display} ({format_pair_convention(source, target)})**")
                hist_df = pd.DataFrame(build_historical_table_rows(analysis.series))
                st.dataframe(
                    hist_df,
                    width="stretch",
                    hide_index=True,
                    height=300,
                    column_config={
                        "Date": st.column_config.TextColumn(width="small"),
                        "Exchange Rate": st.column_config.NumberColumn(format="%.6f", width="small"),
                        "Daily Change": st.column_config.NumberColumn(format="%+.6f", width="small"),
                        "Daily Change (%)": st.column_config.NumberColumn(format="%+.4f%%", width="small"),
                    },
                )
                st.download_button(
                    label=f"Download {analysis.series.source_currency}_{analysis.series.target_currency} CSV",
                    data=hist_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"{analysis.series.source_currency}_{analysis.series.target_currency}_{stats.start_date}_{stats.end_date}.csv",
                    mime="text/csv",
                    key=f"market_csv_{pair_display}",
                )

    with tab_compare:
        st.caption(
            "Compares selected pairs on a normalized Index = 100 scale starting from each pair's "
            "first available ECB observation inside the selected date window."
        )
        default_pair_labels = [f"{a}/{b}" for a, b in CORE_COMPARISON_PAIRS]
        candidate_labels = list(dict.fromkeys(default_pair_labels + [f"{source}/{target}" if source != target else "EUR/GBP"]))
        chosen_labels = st.multiselect(
            "Currency Pairs to Compare",
            options=candidate_labels,
            default=default_pair_labels,
            key="market_compare_pairs",
        )
        parsed_pairs = tuple(
            (lbl.split("/")[0], lbl.split("/")[1]) for lbl in chosen_labels if "/" in lbl
        )
        if not parsed_pairs:
            st.info("Select at least one currency pair above to display the comparison chart.")
        else:
            with st.spinner("Loading multi-pair series..."):
                comp_res = callbacks.load_multi_pair(parsed_pairs, start_dt, end_dt)
            if comp_res.errors:
                for p_err, msg in comp_res.errors.items():
                    st.warning(f"{p_err}: {msg}")
            if comp_res.series_list:
                multi_rows = build_multi_pair_chart_rows(comp_res.series_list)
                st.vega_lite_chart(
                    pd.DataFrame(multi_rows),
                    build_multi_pair_vega_spec(rows=multi_rows, height=310),
                    width="stretch",
                )
                summary_rows = compute_multi_pair_summary_rows(comp_res.series_list)
                if summary_rows:
                    st.markdown("**Cross-Pair Window Summary**")
                    st.dataframe(
                        pd.DataFrame(summary_rows),
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "Currency Pair": st.column_config.TextColumn(width="small"),
                            "Convention": st.column_config.TextColumn(width="medium"),
                            "Start Rate": st.column_config.NumberColumn(format="%.4f", width="small"),
                            "Latest Rate": st.column_config.NumberColumn(format="%.4f", width="small"),
                            "Period Change (%)": st.column_config.NumberColumn(format="%+.2f%%", width="small"),
                            "Daily Volatility (%)": st.column_config.NumberColumn(format="%.3f%%", width="small"),
                            "Observations": st.column_config.NumberColumn(format="%d", width="small"),
                            "Last Date": st.column_config.TextColumn(width="small"),
                        },
                    )

    with tab_converter:
        conv_amount = st.number_input(
            f"Amount to Convert ({source})",
            min_value=0.0,
            value=100.0,
            step=10.0,
            format="%.2f",
            key="converter_amount_input",
        )
        try:
            conv_res = callbacks.convert_amount(float(conv_amount), source, target)
            inv_rate = 1.0 / conv_res.exchange_rate
            r1, r2, r3 = st.columns(3)
            with r1:
                st.metric("Converted Amount", f"{conv_res.converted_amount:,.4f} {conv_res.target_currency}")
            with r2:
                st.metric(f"Exchange Rate (1 {conv_res.source_currency})", f"{format_rate(conv_res.exchange_rate)} {conv_res.target_currency}")
            with r3:
                st.metric(f"Inverse Rate (1 {conv_res.target_currency})", f"{format_rate(inv_rate)} {conv_res.source_currency}")

            st.success(
                f"{conv_res.original_amount:,.2f} {conv_res.source_currency} = "
                f"{conv_res.converted_amount:,.4f} {conv_res.target_currency} "
                f"(Reciprocal: 1 {conv_res.target_currency} = {format_rate(inv_rate)} {conv_res.source_currency})"
            )
            if st.button("Save Conversion to Session History", key="save_conversion_btn"):
                st.session_state.conversion_history.append(
                    {
                        "Timestamp (UTC)": datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S"),
                        "Pair": f"{conv_res.source_currency}/{conv_res.target_currency}",
                        "Input Amount": round(conv_res.original_amount, 2),
                        "Exchange Rate": round(conv_res.exchange_rate, 6),
                        "Converted Amount": round(conv_res.converted_amount, 4),
                    }
                )
        except Exception as exc:  # noqa: BLE001
            render_domain_error(exc)

        st.markdown("**Recent Session Conversions**")
        if st.session_state.conversion_history:
            st.dataframe(
                pd.DataFrame(reversed(st.session_state.conversion_history[-10:])),
                width="stretch",
                hide_index=True,
                column_config={
                    "Timestamp (UTC)": st.column_config.TextColumn(width="medium"),
                    "Pair": st.column_config.TextColumn(width="small"),
                    "Input Amount": st.column_config.NumberColumn(format="%.2f", width="small"),
                    "Exchange Rate": st.column_config.NumberColumn(format="%.6f", width="small"),
                    "Converted Amount": st.column_config.NumberColumn(format="%.4f", width="small"),
                },
            )
        else:
            st.info("No conversions logged in this session yet.")


def render_forecast_lab_workspace(
    catalog: CurrencyCatalog,
    callbacks: DashboardCallbacks,
) -> None:
    """Render Forecast Lab: Forecast Monitor, Projections, and Actual vs Predicted."""
    st.subheader("Forecast Lab & Walk-Forward Monitor")
    st.caption(
        "Evaluates candidate models chronologically via `ForecastingService`. "
        "**PersistenceForecaster** remains the production default per empirical validation."
    )

    source, target = render_pair_controls(catalog, key_prefix="forecast", show_presets=True)
    today_utc = datetime.now(UTC).date()

    c1, c2, c3 = st.columns(3)
    with c1:
        start_dt = st.date_input(
            "Validation Window Start",
            value=today_utc - timedelta(days=DEFAULT_FORECAST_WINDOW_DAYS),
            max_value=today_utc,
            key="forecast_start_date",
        )
    with c2:
        end_dt = st.date_input(
            "Forecast Origin End",
            value=today_utc,
            max_value=today_utc,
            key="forecast_end_date",
        )
    with c3:
        horizon = st.slider(
            "Forecast Horizon (Next ECB Steps)",
            min_value=1,
            max_value=MAX_UI_FORECAST_HORIZON,
            value=1,
            step=1,
            key="forecast_horizon_slider",
        )

    adv1, adv2 = st.columns([1, 2])
    with adv1:
        min_train_size = st.number_input(
            "Min Initial Training Window",
            min_value=4,
            max_value=120,
            value=DEFAULT_MIN_WALK_FORWARD_TRAIN_SIZE,
            step=1,
            key="forecast_min_train_size",
        )
    with adv2:
        use_walk_forward_best = st.checkbox(
            "Experimental: Allow Walk-Forward Winner Override (default keeps PersistenceForecaster)",
            value=False,
            key="forecast_use_wf_best",
        )

    if source == target:
        st.info("Select two distinct currencies (`Base` != `Target`) to run the Forecast Monitor.")
        return

    with st.spinner("Running chronological walk-forward validation..."):
        try:
            bundle = callbacks.generate_forecast(
                source,
                target,
                start_dt,
                end_dt,
                int(horizon),
                int(min_train_size),
                bool(use_walk_forward_best),
            )
            historical_analysis = callbacks.load_historical(source, target, start_dt, end_dt)
        except Exception as exc:  # noqa: BLE001
            render_domain_error(exc)
            return

    fc = bundle.forecast_result
    pair_label = f"{fc.source_currency}/{fc.target_currency}"
    span_days = (end_dt - start_dt).days

    if fc.warning_message:
        st.warning(fc.warning_message)
    if bundle.strategy_note:
        st.info(bundle.strategy_note)

    # Forecast Monitor Metrics
    m_row1 = st.columns(3)
    with m_row1[0]:
        st.metric(
            "Active Forecast Model",
            fc.selected_model_name,
            delta="Production Default" if fc.selected_model_name == bundle.production_model_name else "Experimental Override",
            delta_color="off",
            help="PersistenceForecaster predicts the latest observed rate for next ECB working days.",
        )
    with m_row1[1]:
        st.metric(
            "Forecast Horizon",
            f"{len(bundle.horizon_steps)} ECB Step(s)",
            delta="target_date=None (No fabricated dates)",
            delta_color="off",
        )
    with m_row1[2]:
        st.metric(
            "Historical Observations",
            f"{fc.historical_observations_count} ({span_days}d window)",
            delta=f"{fc.validation_folds_count} folds | min_train={int(min_train_size)}",
            delta_color="off",
            help=f"Evaluation range: {historical_analysis.stats.start_date.isoformat()} to {fc.last_observation_date.isoformat()}.",
        )

    m_row2 = st.columns(3)
    with m_row2[0]:
        st.metric(
            f"Predicted Next Rate (+1, 1 {fc.source_currency})",
            f"{format_rate(fc.forecast_rate)} {fc.target_currency}",
            delta=f"{format_signed_rate(fc.predicted_change)} vs {fc.last_observation_date.isoformat()}",
        )
    with m_row2[1]:
        st.metric(
            f"Walk-Forward MAE ({span_days}d Window)",
            f"{fc.walk_forward_mae:.6f}",
            delta=f"{fc.validation_folds_count} folds ({fc.selected_model_name})",
            delta_color="off",
            help="Out-of-sample MAE aggregated across this window's walk-forward folds. Differs from Overview when date ranges differ.",
        )
    with m_row2[2]:
        st.metric(
            f"Walk-Forward RMSE ({span_days}d Window)",
            f"{fc.walk_forward_rmse:.6f}",
            delta=f"{historical_analysis.stats.start_date.isoformat()} .. {fc.last_observation_date.isoformat()}",
            delta_color="off",
            help="Out-of-sample RMSE aggregated across this window's walk-forward folds.",
        )

    chart_left, chart_right = st.columns(2, gap="medium")
    with chart_left:
        fc_rows = build_forecast_chart_rows(historical_analysis.series, bundle.horizon_steps, tail_points=30)
        st.vega_lite_chart(
            pd.DataFrame(fc_rows),
            build_forecast_vega_spec(
                f"{pair_label} (1 {fc.source_currency} in {fc.target_currency})",
                fc.selected_model_name,
                fc_rows,
                height=320,
            ),
            width="stretch",
        )
    with chart_right:
        avp_rows = build_actual_vs_predicted_rows(bundle.candidate_comparison, fc.selected_model_name, max_points=90)
        st.vega_lite_chart(
            pd.DataFrame(avp_rows),
            build_actual_vs_predicted_vega_spec(
                f"{pair_label} (1 {fc.source_currency} in {fc.target_currency})",
                fc.selected_model_name,
                avp_rows,
                height=320,
            ),
            width="stretch",
        )

    tbl1, tbl2 = st.columns(2, gap="medium")
    with tbl1:
        st.markdown("**Predicted Values (Horizon Projection)**")
        step_table = [
            {
                "Step": step.label,
                "Target Publication": "Next ECB Working Day (Unknown)",
                "Predicted Rate": round(step.predicted_rate, 6),
                "Change vs Origin": round(step.delta_from_last, 6),
                "Change (%)": round(step.pct_from_last, 4),
                "Model": step.model_name,
            }
            for step in bundle.horizon_steps
        ]
        st.dataframe(
            pd.DataFrame(step_table),
            width="stretch",
            hide_index=True,
            column_config={
                "Step": st.column_config.TextColumn(width="small"),
                "Target Publication": st.column_config.TextColumn(width="medium"),
                "Predicted Rate": st.column_config.NumberColumn(format="%.6f", width="small"),
                "Change vs Origin": st.column_config.NumberColumn(format="%+.6f", width="small"),
                "Change (%)": st.column_config.NumberColumn(format="%+.4f%%", width="small"),
                "Model": st.column_config.TextColumn(width="medium"),
            },
        )

    with tbl2:
        st.markdown("**4-Model Walk-Forward Benchmark Comparison**")
        comp_rows = build_comparison_table_rows(
            bundle.candidate_comparison,
            active_model_name=fc.selected_model_name,
            production_model_name=bundle.production_model_name,
        )
        comp_df = pd.DataFrame(comp_rows)
        st.dataframe(
            comp_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Model": st.column_config.TextColumn(width="medium"),
                "Walk-Forward MAE": st.column_config.NumberColumn(format="%.6f", width="small"),
                "Walk-Forward RMSE": st.column_config.NumberColumn(format="%.6f", width="small"),
                "MAE vs Persistence (%)": st.column_config.NumberColumn(format="%+.2f%%", width="small"),
                "Folds": st.column_config.NumberColumn(format="%d", width="small"),
                "Status": st.column_config.TextColumn(width="medium"),
            },
        )

    st.vega_lite_chart(comp_df, build_mae_bar_vega_spec(pair_label), width="stretch")


def render_research_centre_workspace(callbacks: DashboardCallbacks) -> None:
    """Render Research Centre: Empirical Phase 2G, 2I, and 2K Validation Evidence."""
    st.subheader("Research Centre — Empirical Model Evaluation Evidence")
    st.markdown(
        "Controlled experiments across **EUR/USD**, **USD/INR**, and **GBP/USD** "
        "(`2023-01-02` to `2026-11-27` ECB daily fixings) establishing why **`PersistenceForecaster`** "
        "remains the production default."
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Production Baseline", "PersistenceForecaster", delta="y_hat(t+1) = y(t)", delta_color="off")
    with c2:
        st.metric("Phase 2G Walk-Forward", "989 Folds / Pair", delta="Persistence won 3/3 pairs", delta_color="off")
    with c3:
        st.metric("Phase 2I Untouched Test", "150 Folds / Pair", delta="70% / 15% / 15% chronological split", delta_color="off")
    with c4:
        st.metric("Phase 2K Return Suite", "23 Candidates Tested", delta="0/3 pairs met threshold", delta_color="off")

    left_col, right_col = st.columns(2, gap="large")
    with left_col:
        st.markdown(
            """
            <div class="ci-panel">
                <div class="ci-panel-title">Why Persistence Remains Production Default</div>
                <div class="ci-subnote" style="margin-top: 0;">
                    <p><b>Phase 2G (989 Expanding Folds):</b> PersistenceForecaster achieved lower MAE and RMSE than
                    MeanForecaster, LinearRegressionForecaster, and RidgeRegressionForecaster across EUR/USD, USD/INR, and GBP/USD.
                    Regression MAE trailed Persistence by -1.45% to -4.38%.</p>
                    <p><b>Phase 2I (Untouched Final 15% Test):</b> EUR/USD kept Persistence outright. On USD/INR, Ridge won validation
                    (+0.31% MAE) but degraded by -3.12% MAE on untouched test. On GBP/USD, Ridge improved MAE by +0.96% with virtually zero RMSE change (+0.0005%).</p>
                    <p><b>Phase 2K (Return-Space &amp; G10 Cross-Pair ML):</b> Evaluating 23 return-space baselines, univariate lag/volatility regressors,
                    and cross-pair Ridge models against pre-committed criteria (>= +2.0% MAE and >= +0.5% RMSE on >= 2/3 pairs with p &lt; 0.05) yielded
                    <b>0/3 passing pairs</b>.</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right_col:
        st.markdown(
            """
            <div class="ci-panel">
                <div class="ci-panel-title">Methodology &amp; Forecasting Limitations</div>
                <div class="ci-subnote" style="margin-top: 0;">
                    <p><b>Walk-Forward Protocol:</b> Strictly chronological expanding windows (<code>min_train_size=10</code>,
                    <code>step_size=1</code>, <code>horizon=1</code>) with <code>StandardScaler</code> refitted solely on training observations inside each fold.</p>
                    <p><b>Statistical Diagnostics:</b> Phase 2K applied Diebold-Mariano two-sided tests and Clark-West nested comparisons on log-return and reconstructed level errors.</p>
                    <p><b>In-Window Winner's Curse:</b> Using identical validation metrics for both model selection and reporting does not yield an unbiased guarantee of future performance.</p>
                    <p><b>Data Scope:</b> Frankfurter publishes daily ECB fixings (~16:00 CET) without weekend/holiday interpolation (<code>target_date=None</code>); these are never live trading quotes.</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    benchmarks = callbacks.load_benchmarks()
    st.markdown("**Recorded Experimental Comparison Tables (`experiments/*.csv`)**")
    if not benchmarks.experiments_available:
        st.info("Saved experiment CSV tables were not found in `experiments/`.")
        return

    t2g, t2i, t2k = st.tabs(
        [
            "Phase 2G: Expanding Walk-Forward (12 Rows)",
            "Phase 2I: 70/15/15 Validation & Untouched Test (12 Rows)",
            "Phase 2K: 23 Return & Cross-Pair Models (69 Rows)",
        ]
    )
    with t2g:
        if benchmarks.phase_2g_rows:
            st.dataframe(pd.DataFrame(benchmarks.phase_2g_rows), width="stretch", hide_index=True)
    with t2i:
        if benchmarks.phase_2i_rows:
            st.dataframe(pd.DataFrame(benchmarks.phase_2i_rows), width="stretch", hide_index=True)
    with t2k:
        if benchmarks.phase_2k_rows:
            st.dataframe(pd.DataFrame(benchmarks.phase_2k_rows), width="stretch", hide_index=True)
