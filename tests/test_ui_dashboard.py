"""Offline unit and integration tests for UI data services, charts, and Streamlit app."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import app as dashboard_app
from src.api.frankfurter import (
    FrankfurterClient,
    FrankfurterConnectionError,
    InvalidCurrencyError,
)
from src.core.converter import ConversionResult, CurrencyConverter
from src.core.forecasting import ForecastingService, InsufficientObservationsError
from src.core.history import (
    HistoricalObservation,
    HistoricalRateSeries,
    HistoricalRateService,
)
from src.ui import (
    CurrencyDashboardService,
    build_comparison_table_rows,
    build_forecast_chart_rows,
    build_forecast_vega_spec,
    build_historical_chart_rows,
    build_historical_table_rows,
    build_historical_vega_spec,
    build_mae_bar_vega_spec,
    compute_historical_summary,
    load_research_benchmarks,
)

APP_PATH: Path = Path(__file__).resolve().parents[1] / "app.py"


def _make_series(
    source: str = "USD",
    target: str = "EUR",
    start: date = date(2026, 1, 2),
    rates: tuple[float, ...] = (
        0.9000,
        0.9020,
        0.9050,
        0.9030,
        0.9080,
        0.9100,
        0.9090,
        0.9120,
        0.9150,
        0.9140,
        0.9180,
        0.9200,
        0.9190,
        0.9220,
        0.9250,
    ),
) -> HistoricalRateSeries:
    """Create a synthetic HistoricalRateSeries skipping weekends."""
    observations: list[HistoricalObservation] = []
    cur = start
    idx = 0
    while idx < len(rates):
        if cur.weekday() < 5:
            observations.append(HistoricalObservation(date=cur, rate=rates[idx]))
            idx += 1
        cur += timedelta(days=1)

    return HistoricalRateSeries(
        source_currency=source,
        target_currency=target,
        start_date=observations[0].date,
        end_date=observations[-1].date,
        observations=tuple(observations),
    )


def _make_mock_service(series: HistoricalRateSeries | None = None) -> CurrencyDashboardService:
    """Build a CurrencyDashboardService wired exclusively with offline mocks."""
    sample_series = series if series is not None else _make_series()
    mock_client = MagicMock(spec=FrankfurterClient)
    mock_client.get_supported_currencies.return_value = {
        "AUD": "Australian Dollar",
        "EUR": "Euro",
        "GBP": "British Pound",
        "INR": "Indian Rupee",
        "USD": "United States Dollar",
    }
    mock_client.get_latest_rate.side_effect = (
        lambda src, tgt: 1.0 if src == tgt else float(sample_series.rates[-1])
    )

    mock_history = MagicMock(spec=HistoricalRateService)
    mock_history.get_historical_series.return_value = sample_series

    converter = CurrencyConverter(client=mock_client)
    forecasting_service = ForecastingService(history_service=mock_history)
    return CurrencyDashboardService(
        client=mock_client,
        converter=converter,
        history_service=mock_history,
        forecasting_service=forecasting_service,
    )


def test_load_currency_catalog_orders_popular_first() -> None:
    """Supported currencies prioritize POPULAR_CURRENCIES followed by alphabetical order."""
    service = _make_mock_service()
    catalog = service.load_currency_catalog()

    assert catalog.is_live is True
    assert catalog.warning_message is None
    assert catalog.codes == ("USD", "EUR", "GBP", "INR", "AUD")
    assert catalog.names["EUR"] == "Euro"


def test_load_currency_catalog_falls_back_cleanly_on_api_error() -> None:
    """API failures fall back to POPULAR_CURRENCIES without inventing exchange rates."""
    service = _make_mock_service()
    service.client.get_supported_currencies.side_effect = FrankfurterConnectionError("offline")

    catalog = service.load_currency_catalog()
    assert catalog.is_live is False
    assert catalog.warning_message is not None
    assert "USD" in catalog.codes
    assert "EUR" in catalog.codes


def test_get_pair_overview_returns_latest_date_and_delta() -> None:
    """Pair overview extracts last observation date and day-over-day change."""
    series = _make_series(rates=(0.9000, 0.9100, 0.9200))
    service = _make_mock_service(series=series)

    snapshot = service.get_pair_overview("usd", "eur", reference_date=date(2026, 1, 10))
    assert snapshot.source_currency == "USD"
    assert snapshot.target_currency == "EUR"
    assert snapshot.latest_rate == pytest.approx(0.9200)
    assert snapshot.previous_rate == pytest.approx(0.9100)
    assert snapshot.rate_change == pytest.approx(0.0100)
    assert snapshot.rate_pct_change == pytest.approx((0.0100 / 0.9100) * 100.0)
    assert snapshot.last_observation_date == series.dates[-1]
    assert snapshot.is_identity_pair is False


def test_get_pair_overview_identity_pair_and_validation() -> None:
    """Identity pairs report 1.0 parity without invalid history calls; malformed codes fail."""
    service = _make_mock_service()
    snapshot = service.get_pair_overview("USD", "USD")
    assert snapshot.is_identity_pair is True
    assert snapshot.latest_rate == 1.0
    assert snapshot.last_observation_date is None

    with pytest.raises(InvalidCurrencyError):
        service.get_pair_overview("US1", "EUR")


def test_convert_amount_uses_converter() -> None:
    """Currency conversion delegates through CurrencyConverter."""
    service = _make_mock_service()
    result = service.convert_amount(250.0, "USD", "EUR")
    assert isinstance(result, ConversionResult)
    assert result.original_amount == 250.0
    assert result.exchange_rate == pytest.approx(0.9250)
    assert result.converted_amount == pytest.approx(250.0 * 0.9250)


def test_historical_analysis_summary_stats_and_same_currency_guard() -> None:
    """Historical analysis computes accurate min, max, average, and percentage change."""
    series = _make_series(rates=(1.00, 1.10, 0.95, 1.05))
    service = _make_mock_service(series=series)

    analysis = service.get_historical_analysis("USD", "EUR", date(2026, 1, 2), date(2026, 1, 10))
    assert analysis.stats.observations_count == 4
    assert analysis.stats.first_rate == pytest.approx(1.00)
    assert analysis.stats.latest_rate == pytest.approx(1.05)
    assert analysis.stats.min_rate == pytest.approx(0.95)
    assert analysis.stats.min_date == series.dates[2]
    assert analysis.stats.max_rate == pytest.approx(1.10)
    assert analysis.stats.max_date == series.dates[1]
    assert analysis.stats.mean_rate == pytest.approx(1.025)
    assert analysis.stats.period_pct_change == pytest.approx(5.0)

    with pytest.raises(ValueError, match="two different currencies"):
        service.get_historical_analysis("EUR", "EUR", date(2026, 1, 2), date(2026, 1, 10))

    with pytest.raises(ValueError, match="empty"):
        empty_series = HistoricalRateSeries("USD", "EUR", date(2026, 1, 2), date(2026, 1, 5), ())
        compute_historical_summary(empty_series)


def test_generate_forecast_defaults_to_persistence_even_on_linear_trend() -> None:
    """Default forecasting retains PersistenceForecaster while benchmarking all 4 models."""
    # Strong linear ramp favors regression models in walk-forward MAE
    trend_rates = tuple(1.0 + 0.01 * i for i in range(25))
    series = _make_series(rates=trend_rates)
    service = _make_mock_service(series=series)

    bundle = service.generate_forecast(
        source_currency="USD",
        target_currency="EUR",
        start_date=series.start_date,
        end_date=series.end_date,
        horizon=3,
        use_walk_forward_best=False,
    )

    assert bundle.forecast_result.selected_model_name == "PersistenceForecaster"
    assert bundle.forecast_result.target_date is None
    assert len(bundle.candidate_comparison.model_results) == 4
    assert len(bundle.horizon_steps) == 3
    assert [s.label for s in bundle.horizon_steps] == ["Next Obs +1", "Next Obs +2", "Next Obs +3"]
    assert all(s.predicted_rate == pytest.approx(trend_rates[-1]) for s in bundle.horizon_steps)


def test_generate_forecast_walk_forward_override_and_multi_step_fallback() -> None:
    """When walk-forward override picks regression with horizon>1, +2..+h fall back to Persistence."""
    trend_rates = tuple(1.0 + 0.01 * i for i in range(25))
    series = _make_series(rates=trend_rates)
    service = _make_mock_service(series=series)

    bundle = service.generate_forecast(
        source_currency="USD",
        target_currency="EUR",
        start_date=series.start_date,
        end_date=series.end_date,
        horizon=3,
        use_walk_forward_best=True,
    )

    assert bundle.forecast_result.selected_model_name != "PersistenceForecaster"
    assert len(bundle.horizon_steps) == 3
    assert bundle.horizon_steps[0].model_name == bundle.forecast_result.selected_model_name
    assert bundle.horizon_steps[1].model_name == "PersistenceForecaster"
    assert bundle.horizon_steps[1].predicted_rate == pytest.approx(trend_rates[-1])
    assert bundle.strategy_note is not None


def test_generate_forecast_validation_and_short_series_errors() -> None:
    """Invalid horizons, identical pairs, and insufficient history raise explicit errors."""
    short_series = _make_series(rates=(1.0, 1.01, 1.02, 1.03, 1.04))
    service = _make_mock_service(series=short_series)

    with pytest.raises(InsufficientObservationsError):
        service.generate_forecast("USD", "EUR", short_series.start_date, short_series.end_date)

    with pytest.raises(ValueError, match="two different currencies"):
        service.generate_forecast("USD", "USD", short_series.start_date, short_series.end_date)

    with pytest.raises(ValueError, match="Forecast horizon"):
        service.generate_forecast("USD", "EUR", short_series.start_date, short_series.end_date, horizon=0)


def test_load_research_benchmarks_reads_real_or_missing_experiments(tmp_path: Path) -> None:
    """Benchmark loader parses repository experiment CSVs and handles absent directories."""
    real_benchmarks = load_research_benchmarks()
    assert real_benchmarks.experiments_available is True
    assert len(real_benchmarks.phase_2g_rows) == 12
    assert len(real_benchmarks.phase_2i_rows) == 12
    assert len(real_benchmarks.phase_2k_rows) == 69

    missing_benchmarks = load_research_benchmarks(tmp_path / "does_not_exist")
    assert missing_benchmarks.experiments_available is False
    assert missing_benchmarks.phase_2g_rows == ()


def test_chart_and_table_builders_preserve_dates_and_avoid_fabrication() -> None:
    """Chart and table helpers keep authentic dates and clear forecast labels."""
    series = _make_series()
    service = _make_mock_service(series=series)
    bundle = service.generate_forecast("USD", "EUR", series.start_date, series.end_date, horizon=2)

    hist_rows = build_historical_chart_rows(series, average_rate=0.91)
    assert len(hist_rows) == len(series)
    assert hist_rows[-1]["date"] == series.dates[-1].isoformat()

    hist_table = build_historical_table_rows(series)
    assert hist_table[0]["Date"] == series.dates[-1].isoformat()
    assert hist_table[-1]["Daily Change"] is None

    hist_spec = build_historical_vega_spec("USD/EUR", min_rate=0.90, max_rate=0.93)
    assert hist_spec["title"] == "USD/EUR Historical ECB Reference Rates"

    fc_rows = build_forecast_chart_rows(series, bundle.horizon_steps, tail_points=10)
    assert len(fc_rows) == 10 + 1 + 2
    assert fc_rows[-2]["label"] == "+1"
    assert fc_rows[-1]["label"] == "+2"
    assert fc_rows[-1]["series"] == "Model-Generated Forecast"
    assert fc_rows[0]["series"] == "Historical Reference Rate"

    fc_spec = build_forecast_vega_spec("USD/EUR", "PersistenceForecaster", fc_rows)
    assert "PersistenceForecaster" in fc_spec["title"]

    comp_rows = build_comparison_table_rows(bundle.candidate_comparison, "PersistenceForecaster")
    assert len(comp_rows) == 4
    bar_spec = build_mae_bar_vega_spec("USD/EUR")
    assert "MAE" in bar_spec["title"]


def test_app_module_imports_cleanly() -> None:
    """Main Streamlit entrypoint module imports cleanly with defined section list."""
    assert dashboard_app.SECTIONS == (
        "Overview",
        "Currency Converter",
        "Historical Analysis",
        "Forecasting",
        "Model Performance",
    )


def test_streamlit_apptest_navigation_and_views_offline() -> None:
    """End-to-end offline AppTest verifies all five dashboard sections without network access."""
    st.cache_data.clear()
    st.cache_resource.clear()
    mock_service = _make_mock_service()

    with patch("src.ui.CurrencyDashboardService", return_value=mock_service):
        at = AppTest.from_file(APP_PATH)
        at.run(timeout=15)
        assert not at.exception
        assert any(m.label == "Production Forecast Model" and m.value == "PersistenceForecaster" for m in at.metric)

        # Navigate to Currency Converter and exercise session-history save + swap
        at.sidebar.radio(key="nav_section").set_value("Currency Converter").run(timeout=15)
        assert not at.exception
        assert any(m.label == "Converted Amount" for m in at.metric)
        assert at.session_state["base_currency"] == "USD"
        assert at.session_state["target_currency"] == "EUR"
        at.button(key="converter_swap_btn").click().run(timeout=15)
        assert not at.exception
        assert at.session_state["base_currency"] == "EUR"
        assert at.session_state["target_currency"] == "USD"
        at.button(key="save_conversion_btn").click().run(timeout=15)
        assert not at.exception
        assert len(at.session_state["conversion_history"]) == 1

        # Navigate to Historical Analysis and check same-currency info state
        at.sidebar.radio(key="nav_section").set_value("Historical Analysis").run(timeout=15)
        assert not at.exception
        assert any(m.label == "Average Rate" for m in at.metric)
        at.selectbox(key="history_target_inline").set_value("EUR").run(timeout=15)
        assert not at.exception
        assert len(at.info) >= 1
        # Restore distinct pair via sidebar target selector
        at.sidebar.selectbox(key="sidebar_target_select").set_value("USD").run(timeout=15)
        assert not at.exception

        # Navigate to Forecasting with horizon=3
        at.sidebar.radio(key="nav_section").set_value("Forecasting").run(timeout=15)
        assert not at.exception
        assert any(m.label == "Active Forecast Model" and m.value == "PersistenceForecaster" for m in at.metric)
        at.slider(key="forecast_horizon_slider").set_value(3).run(timeout=15)
        assert not at.exception

        # Navigate to Model Performance
        at.sidebar.radio(key="nav_section").set_value("Model Performance").run(timeout=15)
        assert not at.exception
        assert any(m.label == "Baseline Model" and m.value == "PersistenceForecaster" for m in at.metric)

    st.cache_data.clear()
    st.cache_resource.clear()


def test_streamlit_apptest_handles_api_failure_gracefully() -> None:
    """Offline AppTest surfaces friendly error banners instead of crashing when API fails."""
    st.cache_data.clear()
    st.cache_resource.clear()
    failing_service = _make_mock_service()
    failing_service._history_service.get_historical_series.side_effect = FrankfurterConnectionError("Network down")

    with patch("src.ui.CurrencyDashboardService", return_value=failing_service):
        at = AppTest.from_file(APP_PATH)
        at.run(timeout=15)
        assert not at.exception
        assert len(at.error) >= 1

    st.cache_data.clear()
    st.cache_resource.clear()
