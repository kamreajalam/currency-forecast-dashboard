"""Framework-agnostic data, analytics, and benchmark helpers for the Streamlit UI.

Coordinates the existing API, conversion, historical, and forecasting backend
services so presentation code stays thin and offline unit testing stays clean.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from src.api.frankfurter import (
    FrankfurterClient,
    FrankfurterError,
    InvalidCurrencyError,
    get_default_client,
)
from src.core.config import POPULAR_CURRENCIES
from src.core.converter import ConversionResult, CurrencyConverter
from src.core.forecasting import (
    ForecastingService,
    ForecastResult,
    fit_and_forecast_final_model,
    get_default_forecasting_models,
)
from src.core.history import HistoricalRateSeries, HistoricalRateService
from src.ml.dataset import TimeSeriesDataset, prepare_time_series_dataset
from src.ml.models import MeanForecaster, PersistenceForecaster
from src.ml.walk_forward import (
    DEFAULT_MIN_WALK_FORWARD_TRAIN_SIZE,
    DEFAULT_STEP_SIZE,
    WalkForwardComparison,
)

DEFAULT_OVERVIEW_LOOKBACK_DAYS: int = 14
DEFAULT_HISTORY_WINDOW_DAYS: int = 90
DEFAULT_FORECAST_WINDOW_DAYS: int = 180
MAX_UI_FORECAST_HORIZON: int = 5
EXPERIMENTS_DIR: Path = Path(__file__).resolve().parents[2] / "experiments"

ECB_DATA_SOURCE_LABEL: str = "Frankfurter API (ECB daily reference rates)"


@dataclass(frozen=True)
class CurrencyCatalog:
    """Ordered catalog of currency codes and human-readable names."""

    codes: tuple[str, ...]
    names: dict[str, str]
    is_live: bool
    warning_message: str | None = None


@dataclass(frozen=True)
class PairOverviewSnapshot:
    """Latest reference rate snapshot for a selected currency pair."""

    source_currency: str
    target_currency: str
    latest_rate: float
    last_observation_date: date | None
    previous_rate: float | None
    rate_change: float | None
    rate_pct_change: float | None
    data_source: str
    is_identity_pair: bool = False


@dataclass(frozen=True)
class HistoricalSummaryStats:
    """Descriptive statistics computed from authentic historical observations."""

    observations_count: int
    start_date: date
    end_date: date
    first_rate: float
    latest_rate: float
    min_rate: float
    min_date: date
    max_rate: float
    max_date: date
    mean_rate: float
    period_change: float
    period_pct_change: float


@dataclass(frozen=True)
class HistoricalAnalysisResult:
    """Combined historical time series and descriptive statistics."""

    series: HistoricalRateSeries
    stats: HistoricalSummaryStats


@dataclass(frozen=True)
class ForecastStepPoint:
    """Single step in a forecast horizon sequence without fabricated calendar dates."""

    step: int
    label: str
    predicted_rate: float
    delta_from_last: float
    pct_from_last: float
    model_name: str


@dataclass(frozen=True)
class ForecastDashboardBundle:
    """Complete forecast payload combining production forecast and 4-model benchmark."""

    forecast_result: ForecastResult
    horizon_steps: tuple[ForecastStepPoint, ...]
    production_model_name: str
    benchmark_best_model_name: str
    candidate_comparison: WalkForwardComparison
    strategy_note: str | None = None


@dataclass(frozen=True)
class ResearchExperimentBenchmarks:
    """Tabular records loaded from saved Phase 2G, 2I, and 2K evaluation CSVs."""

    phase_2g_rows: tuple[dict[str, str], ...]
    phase_2i_rows: tuple[dict[str, str], ...]
    phase_2k_rows: tuple[dict[str, str], ...]
    experiments_available: bool


def _normalize_currency_code(code: str, field_name: str) -> str:
    """Validate and uppercase a 3-letter alphabetic currency code."""
    if not isinstance(code, str):
        raise InvalidCurrencyError(f"{field_name} currency must be a string.")
    cleaned = code.strip().upper()
    if len(cleaned) != 3 or not cleaned.isalpha():
        raise InvalidCurrencyError(f"{field_name} currency '{code}' must be a 3-letter ISO code.")
    return cleaned


def compute_historical_summary(series: HistoricalRateSeries) -> HistoricalSummaryStats:
    """Compute descriptive summary statistics over a HistoricalRateSeries."""
    if len(series) == 0:
        raise ValueError("Cannot summarize an empty HistoricalRateSeries.")

    observations = series.observations
    first_obs = observations[0]
    last_obs = observations[-1]
    min_obs = min(observations, key=lambda obs: obs.rate)
    max_obs = max(observations, key=lambda obs: obs.rate)
    mean_rate = sum(obs.rate for obs in observations) / len(observations)
    period_change = last_obs.rate - first_obs.rate
    period_pct_change = (period_change / first_obs.rate) * 100.0

    return HistoricalSummaryStats(
        observations_count=len(observations),
        start_date=first_obs.date,
        end_date=last_obs.date,
        first_rate=first_obs.rate,
        latest_rate=last_obs.rate,
        min_rate=min_obs.rate,
        min_date=min_obs.date,
        max_rate=max_obs.rate,
        max_date=max_obs.date,
        mean_rate=mean_rate,
        period_change=period_change,
        period_pct_change=period_pct_change,
    )


def _read_csv_rows(path: Path) -> tuple[dict[str, str], ...]:
    """Read UTF-8 CSV rows into immutable dictionaries if the file exists."""
    if not path.is_file():
        return ()
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return tuple(dict(row) for row in reader)


def load_research_benchmarks(experiments_dir: Path | None = None) -> ResearchExperimentBenchmarks:
    """Load saved Phase 2G, 2I, and 2K evaluation tables from disk without fabricating metrics."""
    base_dir = experiments_dir if experiments_dir is not None else EXPERIMENTS_DIR
    phase_2g = _read_csv_rows(base_dir / "phase_2g_model_comparison.csv")
    phase_2i = _read_csv_rows(base_dir / "phase_2i_model_comparison.csv")
    phase_2k = _read_csv_rows(base_dir / "phase_2k_model_comparison.csv")

    return ResearchExperimentBenchmarks(
        phase_2g_rows=phase_2g,
        phase_2i_rows=phase_2i,
        phase_2k_rows=phase_2k,
        experiments_available=bool(phase_2g or phase_2i or phase_2k),
    )


class CurrencyDashboardService:
    """Dashboard backend coordinator delegating to existing API, core, and ML layers."""

    def __init__(
        self,
        client: FrankfurterClient | None = None,
        converter: CurrencyConverter | None = None,
        history_service: HistoricalRateService | None = None,
        forecasting_service: ForecastingService | None = None,
    ) -> None:
        self._client = client if client is not None else get_default_client()
        self._converter = converter if converter is not None else CurrencyConverter(client=self._client)
        self._history_service = (
            history_service if history_service is not None else HistoricalRateService(client=self._client)
        )
        self._forecasting_service = (
            forecasting_service
            if forecasting_service is not None
            else ForecastingService(history_service=self._history_service)
        )

    @property
    def client(self) -> FrankfurterClient:
        """Return underlying FrankfurterClient."""
        return self._client

    def load_currency_catalog(self) -> CurrencyCatalog:
        """Load supported currency codes prioritized by POPULAR_CURRENCIES."""
        try:
            live_names = self._client.get_supported_currencies()
        except FrankfurterError as exc:
            fallback_names = {code: code for code in POPULAR_CURRENCIES}
            return CurrencyCatalog(
                codes=POPULAR_CURRENCIES,
                names=fallback_names,
                is_live=False,
                warning_message=(
                    f"Could not refresh live currency catalog ({exc}). "
                    "Showing standard priority currency codes; rates still require API connectivity."
                ),
            )

        normalized = {code.strip().upper(): name for code, name in live_names.items() if code.strip()}
        priority = [code for code in POPULAR_CURRENCIES if code in normalized]
        remaining = sorted(code for code in normalized if code not in priority)
        ordered_codes = tuple(priority + remaining)

        if not ordered_codes:
            fallback_names = {code: code for code in POPULAR_CURRENCIES}
            return CurrencyCatalog(
                codes=POPULAR_CURRENCIES,
                names=fallback_names,
                is_live=False,
                warning_message="Live currency catalog was empty; falling back to priority currency codes.",
            )

        return CurrencyCatalog(
            codes=ordered_codes,
            names=normalized,
            is_live=True,
            warning_message=None,
        )

    def get_pair_overview(
        self,
        source_currency: str,
        target_currency: str,
        reference_date: date | None = None,
    ) -> PairOverviewSnapshot:
        """Retrieve latest ECB reference rate and observation date for the selected pair."""
        norm_source = _normalize_currency_code(source_currency, "Source")
        norm_target = _normalize_currency_code(target_currency, "Target")

        if norm_source == norm_target:
            return PairOverviewSnapshot(
                source_currency=norm_source,
                target_currency=norm_target,
                latest_rate=1.0,
                last_observation_date=None,
                previous_rate=1.0,
                rate_change=0.0,
                rate_pct_change=0.0,
                data_source=ECB_DATA_SOURCE_LABEL,
                is_identity_pair=True,
            )

        end_dt = reference_date if reference_date is not None else datetime.now(UTC).date()
        start_dt = end_dt - timedelta(days=DEFAULT_OVERVIEW_LOOKBACK_DAYS)
        series = self._history_service.get_historical_series(
            source_currency=norm_source,
            target_currency=norm_target,
            start_date=start_dt,
            end_date=end_dt,
        )

        last_obs = series.observations[-1]
        prev_obs = series.observations[-2] if len(series.observations) >= 2 else None
        rate_change = (last_obs.rate - prev_obs.rate) if prev_obs is not None else None
        rate_pct_change = (
            ((last_obs.rate - prev_obs.rate) / prev_obs.rate) * 100.0
            if prev_obs is not None
            else None
        )

        return PairOverviewSnapshot(
            source_currency=series.source_currency,
            target_currency=series.target_currency,
            latest_rate=last_obs.rate,
            last_observation_date=last_obs.date,
            previous_rate=prev_obs.rate if prev_obs is not None else None,
            rate_change=rate_change,
            rate_pct_change=rate_pct_change,
            data_source=ECB_DATA_SOURCE_LABEL,
            is_identity_pair=False,
        )

    def convert_amount(
        self,
        amount: float,
        source_currency: str,
        target_currency: str,
    ) -> ConversionResult:
        """Convert a monetary amount via CurrencyConverter."""
        return self._converter.convert(
            amount=amount,
            source_currency=source_currency,
            target_currency=target_currency,
        )

    def get_historical_analysis(
        self,
        source_currency: str,
        target_currency: str,
        start_date: date,
        end_date: date,
    ) -> HistoricalAnalysisResult:
        """Fetch historical observations and compute descriptive statistics."""
        norm_source = _normalize_currency_code(source_currency, "Source")
        norm_target = _normalize_currency_code(target_currency, "Target")
        if norm_source == norm_target:
            raise ValueError("Please select two different currencies to analyze historical exchange rates.")

        series = self._history_service.get_historical_series(
            source_currency=norm_source,
            target_currency=norm_target,
            start_date=start_date,
            end_date=end_date,
        )
        stats = compute_historical_summary(series)
        return HistoricalAnalysisResult(series=series, stats=stats)

    def generate_forecast(
        self,
        source_currency: str,
        target_currency: str,
        start_date: date,
        end_date: date,
        horizon: int = 1,
        min_train_size: int = DEFAULT_MIN_WALK_FORWARD_TRAIN_SIZE,
        step_size: int = DEFAULT_STEP_SIZE,
        use_walk_forward_best: bool = False,
    ) -> ForecastDashboardBundle:
        """Run 4-model walk-forward comparison and generate production Persistence forecast.

        By default, `PersistenceForecaster` is retained as the production default model per
        Phase 2G-2K research findings, even when another candidate achieves a marginal
        in-window MAE advantage. Callers can optionally inspect the lowest-MAE candidate for
        horizon=1 when `use_walk_forward_best=True`.
        """
        norm_source = _normalize_currency_code(source_currency, "Source")
        norm_target = _normalize_currency_code(target_currency, "Target")
        if norm_source == norm_target:
            raise ValueError("Please select two different currencies to generate a forecast.")

        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1 or horizon > MAX_UI_FORECAST_HORIZON:
            raise ValueError(f"Forecast horizon must be an integer between 1 and {MAX_UI_FORECAST_HORIZON}.")

        series = self._history_service.get_historical_series(
            source_currency=norm_source,
            target_currency=norm_target,
            start_date=start_date,
            end_date=end_date,
        )
        dataset: TimeSeriesDataset = prepare_time_series_dataset(series)

        # Delegate full 4-model validation and selection policy to ForecastingService
        full_result = self._forecasting_service.forecast_time_series(
            dataset=dataset,
            min_train_size=min_train_size,
            step_size=step_size,
        )
        comparison = full_result.model_comparison
        benchmark_best_name = full_result.selected_model_name

        production_model = PersistenceForecaster()
        if use_walk_forward_best:
            active_model = next(
                m for m in get_default_forecasting_models() if m.name == benchmark_best_name
            )
            complete_result = full_result
        elif benchmark_best_name == production_model.name:
            active_model = production_model
            complete_result = full_result
        else:
            active_model = production_model
            persistence_wf = comparison.get_result(production_model.name)
            persistence_rate = fit_and_forecast_final_model(model=production_model, dataset=dataset)
            complete_result = ForecastResult(
                source_currency=full_result.source_currency,
                target_currency=full_result.target_currency,
                last_observation_date=full_result.last_observation_date,
                last_observed_rate=full_result.last_observed_rate,
                forecast_rate=persistence_rate,
                selected_model_name=production_model.name,
                walk_forward_mae=persistence_wf.mae,
                walk_forward_rmse=persistence_wf.rmse,
                model_comparison=comparison,
                historical_observations_count=full_result.historical_observations_count,
                validation_folds_count=len(persistence_wf.folds),
                forecast_horizon=1,
                target_date=None,
                warning_message=full_result.warning_message,
            )

        active_forecast_rate = complete_result.forecast_rate

        # Build horizon projections safely within actual model capabilities
        strategy_note: str | None = None
        if isinstance(active_model, (PersistenceForecaster, MeanForecaster)) and horizon > 1:
            fitted_baseline = active_model.__class__().fit(dataset)
            projected_rates = fitted_baseline.predict(horizon=horizon)
            step_model_name = active_model.name
        elif horizon > 1:
            # Regression models only support validated 1-step prediction; multi-step falls
            # back explicitly to Persistence with transparent annotation rather than fabrication.
            persistence_rates = PersistenceForecaster().fit(dataset).predict(horizon=horizon)
            projected_rates = (active_forecast_rate, *persistence_rates[1:])
            step_model_name = active_model.name
            strategy_note = (
                f"{active_model.name} natively supports 1-step forecasting only (validated above). "
                "Steps +2 onward show the Persistence carry-forward baseline."
            )
        else:
            projected_rates = (active_forecast_rate,)
            step_model_name = active_model.name

        if not use_walk_forward_best and benchmark_best_name != production_model.name:
            bench_wf = comparison.get_result(benchmark_best_name)
            pers_wf = comparison.get_result(production_model.name)
            bench_note = (
                f"Walk-forward evaluation showed slightly lower in-window MAE for "
                f"{benchmark_best_name} ({bench_wf.mae:.6f}) than PersistenceForecaster "
                f"({pers_wf.mae:.6f}), but PersistenceForecaster remains the production default "
                "per Phase 2G-2K out-of-sample evidence."
            )
            strategy_note = f"{bench_note} {strategy_note}" if strategy_note else bench_note

        last_rate = complete_result.last_observed_rate
        horizon_steps = tuple(
            ForecastStepPoint(
                step=idx + 1,
                label=f"Next Obs +{idx + 1}",
                predicted_rate=float(rate_val),
                delta_from_last=float(rate_val - last_rate),
                pct_from_last=((float(rate_val) - last_rate) / last_rate) * 100.0,
                model_name=(
                    step_model_name
                    if (idx == 0 or isinstance(active_model, (PersistenceForecaster, MeanForecaster)))
                    else production_model.name
                ),
            )
            for idx, rate_val in enumerate(projected_rates)
        )

        return ForecastDashboardBundle(
            forecast_result=complete_result,
            horizon_steps=horizon_steps,
            production_model_name=production_model.name,
            benchmark_best_model_name=benchmark_best_name,
            candidate_comparison=comparison,
            strategy_note=strategy_note,
        )
