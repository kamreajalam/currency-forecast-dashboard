"""Headless unit and subprocess tests for the decoupled `src.core.intelligence` service."""

from __future__ import annotations

import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import src.core as core_pkg
import src.ui as ui_pkg
import src.ui.dashboard_service as dashboard_shim
from src.api.frankfurter import FrankfurterClient, FrankfurterConnectionError
from src.core import intelligence
from src.core.forecasting import ForecastingService
from src.core.history import (
    HistoricalObservation,
    HistoricalRateSeries,
    HistoricalRateService,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[1]


def _make_series(
    source: str,
    target: str,
    rates: tuple[float, ...],
    start: date = date(2026, 1, 2),
) -> HistoricalRateSeries:
    """Construct a synthetic weekday-only HistoricalRateSeries."""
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


def _make_offline_service(
    rates_by_pair: dict[tuple[str, str], tuple[float, ...]] | None = None,
    failing_pairs: set[tuple[str, str]] | None = None,
) -> intelligence.CurrencyDashboardService:
    """Create a CurrencyDashboardService backed solely by deterministic mocks."""
    default_rates = tuple(0.9000 + 0.0020 * idx for idx in range(25))
    pair_map = rates_by_pair or {}
    failures = failing_pairs or set()

    mock_client = MagicMock(spec=FrankfurterClient)
    mock_client.get_supported_currencies.return_value = {
        "EUR": "Euro",
        "GBP": "British Pound",
        "INR": "Indian Rupee",
        "JPY": "Japanese Yen",
        "USD": "United States Dollar",
    }
    mock_client.get_latest_rate.side_effect = (
        lambda src, tgt: 1.0 if src == tgt else float(pair_map.get((src, tgt), default_rates)[-1])
    )

    def _dynamic_series(
        source_currency: str,
        target_currency: str,
        start_date: date,
        end_date: date,
    ) -> HistoricalRateSeries:
        pair = (source_currency, target_currency)
        if pair in failures:
            raise FrankfurterConnectionError(f"Simulated outage for {source_currency}/{target_currency}")
        rates = pair_map.get(pair, default_rates)
        return _make_series(
            source=source_currency,
            target=target_currency,
            rates=rates,
            start=start_date,
        )

    mock_history = MagicMock(spec=HistoricalRateService)
    mock_history.get_historical_series.side_effect = _dynamic_series

    return intelligence.CurrencyDashboardService(
        client=mock_client,
        history_service=mock_history,
        forecasting_service=ForecastingService(history_service=mock_history),
    )


@pytest.mark.parametrize(
    "import_statement",
    [
        "import sys, src.core.intelligence; assert 'streamlit' not in sys.modules",
        "import sys, src.ui.dashboard_service; assert 'streamlit' not in sys.modules",
        (
            "import sys; "
            "from src.core import CurrencyDashboardService, compute_historical_summary, "
            "build_currency_insights, compute_multi_pair_summary_rows, load_research_benchmarks; "
            "assert 'streamlit' not in sys.modules"
        ),
        (
            "import sys; "
            "from src.ui import CurrencyDashboardService, build_currency_insights, "
            "compute_historical_summary, compute_multi_pair_summary_rows, load_research_benchmarks; "
            "assert 'streamlit' not in sys.modules"
        ),
        "import sys, src.ui.charts; assert 'streamlit' not in sys.modules",
    ],
)
def test_subprocess_headless_imports_do_not_load_streamlit(import_statement: str) -> None:
    """Importing core intelligence, shim, or charts in fresh processes never loads Streamlit."""
    result = subprocess.run(
        [sys.executable, "-c", import_statement],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"STDERR:\n{result.stderr}\nSTDOUT:\n{result.stdout}"


def test_direct_module_references_are_headless_and_lazy_views_only() -> None:
    """Modules `src.core.intelligence` and `src.ui.dashboard_service` do not import streamlit."""
    assert "src.core.intelligence" in sys.modules
    assert "src.ui.dashboard_service" in sys.modules

    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, src.ui.views; print('streamlit' in sys.modules)",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0
    assert probe.stdout.strip() == "True"


def test_backward_compatible_public_imports_and_identity() -> None:
    """All shared intelligence exports resolve identically from core, ui, and shim."""
    expected_public_symbols = (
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
        "build_currency_insights",
        "compute_historical_summary",
        "compute_multi_pair_summary_rows",
        "load_research_benchmarks",
    )

    for symbol_name in expected_public_symbols:
        canonical = getattr(intelligence, symbol_name)
        assert getattr(core_pkg, symbol_name) is canonical
        assert getattr(dashboard_shim, symbol_name) is canonical
        if symbol_name != "EXPERIMENTS_DIR":
            assert getattr(ui_pkg, symbol_name) is canonical

    assert "CurrencyDashboardService" in dir(core_pkg)
    assert "CurrencyDashboardService" in dir(ui_pkg)

    with pytest.raises(AttributeError):
        _ = core_pkg.nonexistent_core_symbol
    with pytest.raises(AttributeError):
        _ = ui_pkg.nonexistent_ui_symbol


def test_historical_analytics_and_currency_insights() -> None:
    """Historical analysis computes accurate descriptive stats, trend, and log-return volatility."""
    service = _make_offline_service(
        rates_by_pair={("EUR", "USD"): (1.0500, 1.0600, 1.0550, 1.0700, 1.0800)}
    )
    analysis = service.get_historical_analysis(
        source_currency="eur",
        target_currency="usd",
        start_date=date(2026, 1, 5),
        end_date=date(2026, 1, 15),
    )

    assert analysis.stats.observations_count == 5
    assert analysis.stats.first_rate == pytest.approx(1.0500)
    assert analysis.stats.latest_rate == pytest.approx(1.0800)
    assert analysis.stats.min_rate == pytest.approx(1.0500)
    assert analysis.stats.max_rate == pytest.approx(1.0800)
    assert analysis.stats.period_change == pytest.approx(0.0300)
    assert analysis.stats.period_pct_change == pytest.approx((0.03 / 1.05) * 100.0)

    insights = intelligence.build_currency_insights(analysis)
    assert insights.pair_label == "EUR/USD"
    assert insights.trend_direction == "Upward"
    assert insights.daily_volatility_pct > 0.0
    assert insights.return_observations_count == 4
    assert insights.active_model_name == "PersistenceForecaster"
    assert insights.forecast_next_rate is None

    empty_series = HistoricalRateSeries(
        source_currency="EUR",
        target_currency="USD",
        start_date=date(2026, 1, 5),
        end_date=date(2026, 1, 6),
        observations=(),
    )
    with pytest.raises(ValueError, match="empty HistoricalRateSeries"):
        intelligence.compute_historical_summary(empty_series)

    with pytest.raises(ValueError, match="two different currencies"):
        service.get_historical_analysis("EUR", "EUR", date(2026, 1, 1), date(2026, 1, 10))


def test_watchlist_handles_identity_and_partial_api_failures() -> None:
    """Watchlist captures failing pairs as item errors without breaking sibling pairs."""
    service = _make_offline_service(
        rates_by_pair={
            ("EUR", "USD"): (1.0800, 1.0900),
            ("GBP", "USD"): (1.2700, 1.2650),
        },
        failing_pairs={("USD", "INR")},
    )
    watchlist = service.get_watchlist(
        pairs=(("EUR", "USD"), ("USD", "INR"), ("USD", "USD"), ("GBP", "USD")),
        reference_date=date(2026, 2, 1),
    )

    assert len(watchlist) == 4
    assert watchlist[0].pair == "EUR/USD"
    assert watchlist[0].latest_rate == pytest.approx(1.0900)
    assert watchlist[0].absolute_change == pytest.approx(0.0100)
    assert watchlist[0].error_message is None

    assert watchlist[1].pair == "USD/INR"
    assert watchlist[1].latest_rate is None
    assert "Simulated outage" in (watchlist[1].error_message or "")

    assert watchlist[2].pair == "USD/USD"
    assert watchlist[2].latest_rate == pytest.approx(1.0)
    assert watchlist[2].observation_date is None

    assert watchlist[3].pair == "GBP/USD"
    assert watchlist[3].latest_rate == pytest.approx(1.2650)
    assert watchlist[3].absolute_change == pytest.approx(-0.0050)


def test_multi_pair_comparison_and_summary_rows() -> None:
    """Multi-pair comparison handles skips/errors cleanly and formats summary rows."""
    service = _make_offline_service(
        rates_by_pair={
            ("EUR", "USD"): (1.0800, 1.0850, 1.0900, 1.0950),
            ("GBP", "USD"): (1.2500, 1.2520, 1.2540, 1.2560),
        },
        failing_pairs={("USD", "INR")},
    )
    result = service.get_multi_pair_comparison(
        pairs=(("EUR", "USD"), ("USD", "USD"), ("USD", "INR"), ("GBP", "USD")),
        start_date=date(2026, 1, 2),
        end_date=date(2026, 1, 15),
    )

    assert len(result.series_list) == 2
    assert "USD/USD" in result.errors
    assert "USD/INR" in result.errors

    rows = intelligence.compute_multi_pair_summary_rows(result.series_list)
    assert len(rows) == 2
    assert rows[0]["Currency Pair"] == "EUR/USD"
    assert rows[0]["Convention"] == "1 EUR in USD"
    assert rows[0]["Observations"] == 4
    assert rows[1]["Currency Pair"] == "GBP/USD"


def test_load_research_benchmarks_reads_real_and_missing_dirs(tmp_path: Path) -> None:
    """Research CSV loader preserves saved Phase 2G/2I/2K rows and handles missing paths."""
    benchmarks = intelligence.load_research_benchmarks()
    assert benchmarks.experiments_available is True
    assert len(benchmarks.phase_2g_rows) > 0
    assert len(benchmarks.phase_2i_rows) > 0
    assert len(benchmarks.phase_2k_rows) > 0

    missing = intelligence.load_research_benchmarks(experiments_dir=tmp_path / "absent")
    assert missing.experiments_available is False
    assert missing.phase_2g_rows == ()
    assert missing.phase_2i_rows == ()
    assert missing.phase_2k_rows == ()


def test_generate_forecast_retains_persistence_production_default() -> None:
    """Production forecast retains PersistenceForecaster even when regression wins in-window MAE."""
    linear_rates = tuple(1.1000 + 0.0050 * idx for idx in range(25))
    service = _make_offline_service(rates_by_pair={("EUR", "USD"): linear_rates})

    bundle = service.generate_forecast(
        source_currency="EUR",
        target_currency="USD",
        start_date=date(2026, 1, 2),
        end_date=date(2026, 2, 10),
        horizon=3,
        min_train_size=12,
    )

    fc = bundle.forecast_result
    assert bundle.production_model_name == "PersistenceForecaster"
    assert fc.selected_model_name == "PersistenceForecaster"
    assert bundle.benchmark_best_model_name != "PersistenceForecaster"
    assert fc.target_date is None
    assert fc.forecast_rate == pytest.approx(linear_rates[-1])
    assert fc.forecast_horizon == 1
    assert len(bundle.horizon_steps) == 3
    assert all(step.model_name == "PersistenceForecaster" for step in bundle.horizon_steps)
    assert all(step.predicted_rate == pytest.approx(linear_rates[-1]) for step in bundle.horizon_steps)
    assert bundle.strategy_note is not None
    assert "PersistenceForecaster remains the production default" in bundle.strategy_note

    mit_license = REPO_ROOT / "LICENSE"
    assert mit_license.is_file()
    license_text = mit_license.read_text(encoding="utf-8")
    assert "MIT License" in license_text
    assert "Copyright (c) 2026 Md Kamreaj Alam" in license_text
