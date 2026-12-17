"""Headless JSON CLI exposing Currency Intelligence backend services to AI agents.

Delegates all FX conversion, historical analytics, multi-pair comparison,
walk-forward forecasting, and saved benchmark queries to `src.core.intelligence`
without duplicating business logic or importing Streamlit.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, NoReturn, TextIO

SCHEMA_VERSION: str = "1.0"
DEFAULT_DATA_SOURCE: str = "Frankfurter API (ECB daily reference rates)"
DEFAULT_RATE_TYPE: str = "ECB daily reference rate (non-executable)"

EXIT_SUCCESS: int = 0
EXIT_UNEXPECTED_ERROR: int = 1
EXIT_INVALID_ARGUMENT: int = 2
EXIT_INVALID_CURRENCY: int = 3
EXIT_INSUFFICIENT_DATA: int = 4
EXIT_API_ERROR: int = 5

VALID_COMMANDS: tuple[str, ...] = ("convert", "history", "compare", "forecast", "research")

ECB_LIMITATIONS: tuple[str, ...] = (
    "Rates reflect European Central Bank (ECB) daily reference rates published around 16:00 CET on ESCB working days, not live bid/ask or executable trading quotes.",
    "Weekends and ECB bank holidays contain no rate observations and are never interpolated or fabricated.",
)


class CliArgumentError(ValueError):
    """Raised when CLI flags, dates, pairs, or numeric bounds are invalid."""


class _JsonArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that emits structured JSON errors without plain-text tracebacks."""

    def error(self, message: str) -> NoReturn:
        raise CliArgumentError(message)


def _bootstrap_project_root() -> None:
    """Ensure the repository root containing `src.core.intelligence` is importable."""
    script_path = Path(__file__).resolve()
    candidates = [script_path.parents[idx] for idx in range(1, len(script_path.parents))]
    candidates.append(Path.cwd().resolve())

    for candidate in candidates:
        if (candidate / "src" / "core" / "intelligence.py").is_file():
            candidate_str = str(candidate)
            if candidate_str not in sys.path:
                sys.path.insert(0, candidate_str)
            return


def _load_backend() -> dict[str, Any]:
    """Lazily import framework-independent backend modules after path resolution."""
    _bootstrap_project_root()

    from src.api.frankfurter import (
        FrankfurterAPIError,
        FrankfurterConnectionError,
        FrankfurterError,
        FrankfurterResponseError,
        InvalidCurrencyError,
        InvalidDateRangeError,
        UnsupportedCurrencyError,
    )
    from src.core.forecasting import (
        ForecastingError,
        InsufficientObservationsError,
    )
    from src.core.history import (
        EmptyHistoricalDataError,
        HistoricalDataError,
    )
    from src.core.intelligence import (
        CORE_COMPARISON_PAIRS,
        DEFAULT_FORECAST_WINDOW_DAYS,
        DEFAULT_HISTORY_WINDOW_DAYS,
        DEFAULT_OVERVIEW_LOOKBACK_DAYS,
        ECB_DATA_SOURCE_LABEL,
        MAX_UI_FORECAST_HORIZON,
        CurrencyDashboardService,
        _normalize_currency_code,
        build_currency_insights,
        compute_multi_pair_summary_rows,
        load_research_benchmarks,
    )
    from src.ml.dataset import InsufficientDataError
    from src.ml.features import InsufficientHistoryError
    from src.ml.walk_forward import DEFAULT_MIN_WALK_FORWARD_TRAIN_SIZE

    return {
        "CORE_COMPARISON_PAIRS": CORE_COMPARISON_PAIRS,
        "CurrencyDashboardService": CurrencyDashboardService,
        "DEFAULT_FORECAST_WINDOW_DAYS": DEFAULT_FORECAST_WINDOW_DAYS,
        "DEFAULT_HISTORY_WINDOW_DAYS": DEFAULT_HISTORY_WINDOW_DAYS,
        "DEFAULT_MIN_WALK_FORWARD_TRAIN_SIZE": DEFAULT_MIN_WALK_FORWARD_TRAIN_SIZE,
        "DEFAULT_OVERVIEW_LOOKBACK_DAYS": DEFAULT_OVERVIEW_LOOKBACK_DAYS,
        "ECB_DATA_SOURCE_LABEL": ECB_DATA_SOURCE_LABEL,
        "EmptyHistoricalDataError": EmptyHistoricalDataError,
        "ForecastingError": ForecastingError,
        "FrankfurterAPIError": FrankfurterAPIError,
        "FrankfurterConnectionError": FrankfurterConnectionError,
        "FrankfurterError": FrankfurterError,
        "FrankfurterResponseError": FrankfurterResponseError,
        "HistoricalDataError": HistoricalDataError,
        "InsufficientDataError": InsufficientDataError,
        "InsufficientHistoryError": InsufficientHistoryError,
        "InsufficientObservationsError": InsufficientObservationsError,
        "InvalidCurrencyError": InvalidCurrencyError,
        "InvalidDateRangeError": InvalidDateRangeError,
        "MAX_UI_FORECAST_HORIZON": MAX_UI_FORECAST_HORIZON,
        "UnsupportedCurrencyError": UnsupportedCurrencyError,
        "build_currency_insights": build_currency_insights,
        "compute_multi_pair_summary_rows": compute_multi_pair_summary_rows,
        "load_research_benchmarks": load_research_benchmarks,
        "normalize_currency_code": _normalize_currency_code,
    }


def _build_success_envelope(
    command: str,
    observed: dict[str, Any],
    *,
    model_generated: dict[str, Any] | None = None,
    data_source: str = DEFAULT_DATA_SOURCE,
    limitations: Sequence[str] = (),
) -> dict[str, Any]:
    """Wrap command output in the canonical Currency Intelligence JSON envelope."""
    return {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "command": command,
        "data_source": data_source,
        "rate_type": DEFAULT_RATE_TYPE,
        "observed": observed,
        "model_generated": model_generated,
        "limitations": [*ECB_LIMITATIONS, *limitations],
    }


def _build_error_envelope(
    command: str | None,
    *,
    error_code: str,
    error_type: str,
    message: str,
    exit_code: int,
    data_source: str = DEFAULT_DATA_SOURCE,
) -> dict[str, Any]:
    """Build a structured JSON error payload with no traceback noise."""
    return {
        "ok": False,
        "schema_version": SCHEMA_VERSION,
        "command": command,
        "data_source": data_source,
        "rate_type": DEFAULT_RATE_TYPE,
        "error": {
            "code": error_code,
            "type": error_type,
            "message": message,
            "exit_code": exit_code,
        },
        "observed": None,
        "model_generated": None,
        "limitations": [
            "No partial, interpolated, or fabricated financial values are returned when an error occurs."
        ],
    }


def _parse_iso_date(raw_value: str, flag_name: str) -> date:
    """Strictly parse a YYYY-MM-DD calendar date string."""
    cleaned = raw_value.strip()
    if (
        len(cleaned) != 10
        or cleaned[4] != "-"
        or cleaned[7] != "-"
        or not (cleaned[:4].isdigit() and cleaned[5:7].isdigit() and cleaned[8:10].isdigit())
    ):
        raise CliArgumentError(f"{flag_name} must use strict YYYY-MM-DD format, got '{raw_value}'.")
    try:
        return date.fromisoformat(cleaned)
    except ValueError as exc:
        raise CliArgumentError(
            f"{flag_name} must be a valid calendar date in YYYY-MM-DD format, got '{raw_value}'."
        ) from exc


def _parse_finite_float(raw_value: Any, flag_name: str) -> float:
    """Parse a finite non-boolean numeric value from a CLI flag."""
    if isinstance(raw_value, bool):
        raise CliArgumentError(f"{flag_name} must be a finite number.")
    try:
        parsed = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise CliArgumentError(f"{flag_name} must be a valid number, got '{raw_value}'.") from exc
    if not math.isfinite(parsed):
        raise CliArgumentError(f"{flag_name} must be finite, got '{raw_value}'.")
    return parsed


def _parse_positive_int(
    raw_value: Any,
    flag_name: str,
    *,
    minimum: int = 1,
    maximum: int | None = None,
) -> int:
    """Parse a bounded positive integer from a CLI flag."""
    if isinstance(raw_value, bool):
        raise CliArgumentError(f"{flag_name} must be an integer.")
    if not isinstance(raw_value, int):
        raise CliArgumentError(f"{flag_name} must be an integer, got '{raw_value}'.")
    if raw_value < minimum:
        raise CliArgumentError(f"{flag_name} must be >= {minimum}, got {raw_value}.")
    if maximum is not None and raw_value > maximum:
        raise CliArgumentError(f"{flag_name} must be <= {maximum}, got {raw_value}.")
    return raw_value


def _resolve_date_window(
    *,
    days: int | None,
    start_raw: str | None,
    end_raw: str | None,
    default_days: int,
) -> tuple[date, date]:
    """Resolve requested [start_date, end_date] bounds safely using UTC calendar dates."""
    if days is not None and start_raw is not None:
        raise CliArgumentError("Specify either --days or --start, not both.")

    end_date = _parse_iso_date(end_raw, "--end") if end_raw is not None else datetime.now(UTC).date()
    if start_raw is not None:
        start_date = _parse_iso_date(start_raw, "--start")
    else:
        lookback = default_days if days is None else _parse_positive_int(days, "--days", minimum=1)
        start_date = end_date - timedelta(days=lookback)

    if start_date > end_date:
        raise CliArgumentError(
            f"Resolved start date ({start_date.isoformat()}) cannot be after end date ({end_date.isoformat()})."
        )
    return start_date, end_date


def _parse_pair_token(
    raw_pair: str,
    normalize_currency_code: Any,
) -> tuple[str, str]:
    """Parse a `BASE/TARGET` string into normalized 3-letter currency codes."""
    if not isinstance(raw_pair, str) or "/" not in raw_pair:
        raise CliArgumentError(f"Currency pair '{raw_pair}' must use BASE/TARGET format (e.g. EUR/USD).")
    parts = raw_pair.split("/")
    if len(parts) != 2:
        raise CliArgumentError(f"Currency pair '{raw_pair}' must use BASE/TARGET format (e.g. EUR/USD).")
    src = normalize_currency_code(parts[0], "Source")
    tgt = normalize_currency_code(parts[1], "Target")
    return src, tgt


def _parse_pairs_list(
    raw_tokens: Sequence[str] | None,
    backend: dict[str, Any],
) -> tuple[tuple[str, str], ...]:
    """Parse space- or comma-separated pairs, defaulting to CORE_COMPARISON_PAIRS."""
    if not raw_tokens:
        return tuple(backend["CORE_COMPARISON_PAIRS"])

    normalize = backend["normalize_currency_code"]
    parsed: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for token in raw_tokens:
        for piece in token.split(","):
            cleaned = piece.strip()
            if not cleaned:
                continue
            pair = _parse_pair_token(cleaned, normalize)
            if pair not in seen:
                seen.add(pair)
                parsed.append(pair)

    if not parsed:
        raise CliArgumentError("At least one valid BASE/TARGET currency pair must be provided.")
    return tuple(parsed)


def _classify_exception(exc: Exception, backend: dict[str, Any]) -> tuple[int, str]:
    """Map CLI and backend exceptions cleanly to deterministic exit and error codes."""
    if isinstance(exc, CliArgumentError):
        return EXIT_INVALID_ARGUMENT, "INVALID_ARGUMENT"
    if isinstance(exc, backend["InvalidCurrencyError"]):
        return EXIT_INVALID_CURRENCY, "INVALID_CURRENCY"
    if isinstance(exc, backend["UnsupportedCurrencyError"]):
        return EXIT_INVALID_CURRENCY, "UNSUPPORTED_CURRENCY"
    if isinstance(exc, backend["InvalidDateRangeError"]):
        return EXIT_INVALID_ARGUMENT, "INVALID_DATE_RANGE"
    if isinstance(
        exc,
        (
            backend["EmptyHistoricalDataError"],
            backend["InsufficientObservationsError"],
            backend["InsufficientDataError"],
            backend["InsufficientHistoryError"],
        ),
    ):
        return EXIT_INSUFFICIENT_DATA, "INSUFFICIENT_DATA"
    if isinstance(exc, backend["FrankfurterConnectionError"]):
        return EXIT_API_ERROR, "API_CONNECTION_ERROR"
    if isinstance(exc, backend["FrankfurterAPIError"]):
        return EXIT_API_ERROR, "API_HTTP_ERROR"
    if isinstance(exc, (backend["FrankfurterResponseError"], backend["FrankfurterError"])):
        return EXIT_API_ERROR, "API_RESPONSE_ERROR"
    if isinstance(exc, backend["HistoricalDataError"]):
        return EXIT_API_ERROR, "HISTORICAL_DATA_ERROR"
    if isinstance(exc, backend["ForecastingError"]):
        return EXIT_INSUFFICIENT_DATA, "FORECASTING_ERROR"
    if isinstance(exc, ValueError):
        return EXIT_INVALID_ARGUMENT, "INVALID_ARGUMENT"
    return EXIT_UNEXPECTED_ERROR, "UNEXPECTED_ERROR"


def _handle_convert(args: argparse.Namespace, service: Any, backend: dict[str, Any]) -> dict[str, Any]:
    """Execute the `convert` command against CurrencyDashboardService."""
    amount = _parse_finite_float(args.amount, "--amount")
    result = service.convert_amount(
        amount=amount,
        source_currency=args.base,
        target_currency=args.target,
    )
    inverse_rate = 1.0 / result.exchange_rate

    observed = {
        "pair": f"{result.source_currency}/{result.target_currency}",
        "base_currency": result.source_currency,
        "target_currency": result.target_currency,
        "convention": f"1 {result.source_currency} in {result.target_currency}",
        "original_amount": result.original_amount,
        "exchange_rate": result.exchange_rate,
        "inverse_rate": inverse_rate,
        "converted_amount": result.converted_amount,
        "is_identity_pair": result.source_currency == result.target_currency,
    }
    return _build_success_envelope(
        "convert",
        observed,
        model_generated=None,
        data_source=backend["ECB_DATA_SOURCE_LABEL"],
        limitations=(
            "Conversion is an indicative unrounded calculation using the latest available ECB daily reference rate without bid/ask spread or transaction fees.",
        ),
    )


def _handle_history(args: argparse.Namespace, service: Any, backend: dict[str, Any]) -> dict[str, Any]:
    """Execute the `history` command using shared historical analysis and insights helpers."""
    start_date, end_date = _resolve_date_window(
        days=args.days,
        start_raw=args.start,
        end_raw=args.end,
        default_days=backend["DEFAULT_HISTORY_WINDOW_DAYS"],
    )
    analysis = service.get_historical_analysis(
        source_currency=args.base,
        target_currency=args.target,
        start_date=start_date,
        end_date=end_date,
    )
    insights = backend["build_currency_insights"](analysis)
    stats = analysis.stats
    series = analysis.series

    series_rows = (
        [{"date": obs.date.isoformat(), "rate": obs.rate} for obs in series.observations]
        if args.include_series
        else []
    )

    observed = {
        "pair": insights.pair_label,
        "base_currency": series.source_currency,
        "target_currency": series.target_currency,
        "convention": f"1 {series.source_currency} in {series.target_currency}",
        "requested_start_date": start_date.isoformat(),
        "requested_end_date": end_date.isoformat(),
        "actual_start_date": stats.start_date.isoformat(),
        "actual_end_date": stats.end_date.isoformat(),
        "observations_count": stats.observations_count,
        "first_rate": stats.first_rate,
        "latest_rate": stats.latest_rate,
        "mean_rate": stats.mean_rate,
        "min_rate": stats.min_rate,
        "min_date": stats.min_date.isoformat(),
        "max_rate": stats.max_rate,
        "max_date": stats.max_date.isoformat(),
        "period_change": stats.period_change,
        "period_pct_change": stats.period_pct_change,
        "trend_direction": insights.trend_direction,
        "daily_volatility_pct": insights.daily_volatility_pct,
        "return_observations_count": insights.return_observations_count,
        "include_series": bool(args.include_series),
        "series": series_rows,
    }
    return _build_success_envelope(
        "history",
        observed,
        model_generated=None,
        data_source=backend["ECB_DATA_SOURCE_LABEL"],
        limitations=(
            "Historical statistics and daily log-return volatility (sample std dev, ddof=1) reflect observed ECB trading days only.",
        ),
    )


def _raise_total_compare_failure(errors: dict[str, str], backend: dict[str, Any]) -> NoReturn:
    """Translate total multi-pair retrieval failure into the matching domain exception."""
    messages = list(errors.values())
    joined = f"All currency pairs failed during comparison: {errors}"
    if messages and all("Unsupported currency" in msg for msg in messages):
        raise backend["UnsupportedCurrencyError"](joined)
    if messages and all("Invalid" in msg and "currency" in msg.lower() for msg in messages):
        raise backend["InvalidCurrencyError"](joined)
    if messages and all(
        "No historical exchange rate" in msg or "Skipped identical currency pair" in msg
        for msg in messages
    ):
        raise backend["EmptyHistoricalDataError"](joined)
    raise backend["FrankfurterError"](joined)


def _handle_compare(args: argparse.Namespace, service: Any, backend: dict[str, Any]) -> dict[str, Any]:
    """Execute the `compare` command in either `summary` or `watchlist` mode."""
    pairs = _parse_pairs_list(args.pairs, backend)
    mode = args.mode

    if mode == "watchlist":
        if args.start is not None or args.days is not None:
            raise CliArgumentError(
                "--start and --days are only valid with --mode summary; watchlist uses a 14-day lookback ending at --end."
            )
        end_date = _parse_iso_date(args.end, "--end") if args.end is not None else datetime.now(UTC).date()
        watchlist_items = service.get_watchlist(pairs=pairs, reference_date=end_date)

        latest_rates: list[dict[str, Any]] = []
        errors: dict[str, str] = {}
        success_count = 0
        for item in watchlist_items:
            row = {
                "pair": item.pair,
                "base_currency": item.source_currency,
                "target_currency": item.target_currency,
                "convention": f"1 {item.source_currency} in {item.target_currency}",
                "latest_rate": item.latest_rate,
                "previous_rate": item.previous_rate,
                "absolute_change": item.absolute_change,
                "pct_change": item.pct_change,
                "observation_date": item.observation_date.isoformat() if item.observation_date else None,
                "error_message": item.error_message,
            }
            latest_rates.append(row)
            if item.error_message is not None:
                errors[item.pair] = item.error_message
            else:
                success_count += 1

        if success_count == 0 and errors:
            _raise_total_compare_failure(errors, backend)

        observed = {
            "mode": "watchlist",
            "reference_end_date": end_date.isoformat(),
            "lookback_days": backend["DEFAULT_OVERVIEW_LOOKBACK_DAYS"],
            "requested_pairs": [f"{src}/{tgt}" for src, tgt in pairs],
            "pair_summaries": latest_rates,
            "normalized_comparison": None,
            "latest_reference_rates": latest_rates,
            "errors": errors,
        }
        return _build_success_envelope(
            "compare",
            observed,
            model_generated=None,
            data_source=backend["ECB_DATA_SOURCE_LABEL"],
            limitations=(
                "Watchlist mode compares only the two most recent available ECB observations within a 14-day lookback window.",
            ),
        )

    start_date, end_date = _resolve_date_window(
        days=args.days,
        start_raw=args.start,
        end_raw=args.end,
        default_days=backend["DEFAULT_HISTORY_WINDOW_DAYS"],
    )
    comparison_result = service.get_multi_pair_comparison(
        pairs=pairs,
        start_date=start_date,
        end_date=end_date,
    )
    if not comparison_result.series_list:
        if comparison_result.errors:
            _raise_total_compare_failure(comparison_result.errors, backend)
        raise backend["EmptyHistoricalDataError"](
            "No historical series retrieved for the requested pairs."
        )

    raw_summary_rows = backend["compute_multi_pair_summary_rows"](comparison_result.series_list)
    summary_by_pair = {row["Currency Pair"]: row for row in raw_summary_rows}

    pair_summaries: list[dict[str, Any]] = []
    latest_reference_rates: list[dict[str, Any]] = []
    normalized_comparison: dict[str, dict[str, Any]] = {}

    for series in comparison_result.series_list:
        pair_label = f"{series.source_currency}/{series.target_currency}"
        last_obs = series.observations[-1]
        prev_obs = series.observations[-2] if len(series.observations) >= 2 else None
        abs_change = (last_obs.rate - prev_obs.rate) if prev_obs is not None else None
        pct_change = (
            ((last_obs.rate - prev_obs.rate) / prev_obs.rate) * 100.0
            if prev_obs is not None
            else None
        )
        stats_row = summary_by_pair.get(pair_label, {})

        pair_summaries.append(
            {
                "pair": pair_label,
                "convention": stats_row.get("Convention", f"1 {series.source_currency} in {series.target_currency}"),
                "start_rate": stats_row.get("Start Rate", series.observations[0].rate),
                "latest_rate": last_obs.rate,
                "previous_rate": prev_obs.rate if prev_obs is not None else None,
                "latest_change": abs_change,
                "latest_pct_change": pct_change,
                "period_pct_change": stats_row.get("Period Change (%)"),
                "daily_volatility_pct": stats_row.get("Daily Volatility (%)"),
                "observations_count": stats_row.get("Observations", len(series)),
                "actual_start_date": series.observations[0].date.isoformat(),
                "last_date": last_obs.date.isoformat(),
            }
        )

        latest_reference_rates.append(
            {
                "pair": pair_label,
                "base_currency": series.source_currency,
                "target_currency": series.target_currency,
                "convention": f"1 {series.source_currency} in {series.target_currency}",
                "latest_rate": last_obs.rate,
                "previous_rate": prev_obs.rate if prev_obs is not None else None,
                "absolute_change": abs_change,
                "pct_change": pct_change,
                "observation_date": last_obs.date.isoformat(),
                "previous_observation_date": prev_obs.date.isoformat() if prev_obs is not None else None,
            }
        )

        first_rate = series.observations[0].rate
        norm_points = [
            {
                "date": obs.date.isoformat(),
                "raw_rate": obs.rate,
                "indexed_rate": (obs.rate / first_rate) * 100.0,
                "pct_change": ((obs.rate - first_rate) / first_rate) * 100.0,
            }
            for obs in series.observations
        ]
        index_values = [pt["indexed_rate"] for pt in norm_points]
        normalized_comparison[pair_label] = {
            "base_index": 100.0,
            "first_date": series.observations[0].date.isoformat(),
            "latest_date": last_obs.date.isoformat(),
            "latest_index": norm_points[-1]["indexed_rate"],
            "min_index": min(index_values),
            "max_index": max(index_values),
            "points": norm_points,
        }

    observed = {
        "mode": "summary",
        "requested_start_date": start_date.isoformat(),
        "requested_end_date": end_date.isoformat(),
        "requested_pairs": [f"{src}/{tgt}" for src, tgt in pairs],
        "pair_summaries": pair_summaries,
        "normalized_comparison": normalized_comparison,
        "latest_reference_rates": latest_reference_rates,
        "errors": comparison_result.errors,
    }
    return _build_success_envelope(
        "compare",
        observed,
        model_generated=None,
        data_source=backend["ECB_DATA_SOURCE_LABEL"],
        limitations=(
            "Normalized indices set each pair's first available observation in the requested window equal to 100.0.",
        ),
    )


def _handle_forecast(args: argparse.Namespace, service: Any, backend: dict[str, Any]) -> dict[str, Any]:
    """Execute the `forecast` command, preserving Persistence default and target_date=None."""
    days = (
        backend["DEFAULT_FORECAST_WINDOW_DAYS"]
        if args.days is None
        else _parse_positive_int(args.days, "--days", minimum=1)
    )
    horizon = _parse_positive_int(
        args.horizon,
        "--horizon",
        minimum=1,
        maximum=backend["MAX_UI_FORECAST_HORIZON"],
    )
    min_train_size = _parse_positive_int(
        args.min_train_size,
        "--min-train-size",
        minimum=backend["DEFAULT_MIN_WALK_FORWARD_TRAIN_SIZE"],
    )
    end_date = _parse_iso_date(args.end, "--end") if args.end is not None else datetime.now(UTC).date()
    start_date = end_date - timedelta(days=days)

    bundle = service.generate_forecast(
        source_currency=args.base,
        target_currency=args.target,
        start_date=start_date,
        end_date=end_date,
        horizon=horizon,
        min_train_size=min_train_size,
        use_walk_forward_best=bool(args.experimental_best),
    )
    fc = bundle.forecast_result

    # Preserve unknown future ECB publication dates explicitly as None (JSON null).
    serialized_target_date = fc.target_date.isoformat() if fc.target_date is not None else None
    forecast_steps = [
        {
            "step": step.step,
            "label": step.label,
            "target_date": serialized_target_date,
            "predicted_rate": step.predicted_rate,
            "delta_from_last": step.delta_from_last,
            "pct_from_last": step.pct_from_last,
            "model_name": step.model_name,
        }
        for step in bundle.horizon_steps
    ]

    model_comparison = list(bundle.candidate_comparison.summary())

    observed = {
        "pair": f"{fc.source_currency}/{fc.target_currency}",
        "base_currency": fc.source_currency,
        "target_currency": fc.target_currency,
        "convention": f"1 {fc.source_currency} in {fc.target_currency}",
        "requested_start_date": start_date.isoformat(),
        "requested_end_date": end_date.isoformat(),
        "last_observation_date": fc.last_observation_date.isoformat(),
        "last_observed_rate": fc.last_observed_rate,
        "historical_observations_count": fc.historical_observations_count,
    }

    model_generated = {
        "production_default_model": bundle.production_model_name,
        "selected_model": fc.selected_model_name,
        "benchmark_best_model": bundle.benchmark_best_model_name,
        "experimental_override_active": bool(args.experimental_best),
        "forecast_horizon": horizon,
        "target_date": serialized_target_date,
        "forecast_rate": fc.forecast_rate,
        "predicted_change": fc.forecast_rate - fc.last_observed_rate,
        "predicted_pct_change": fc.predicted_pct_change,
        "walk_forward_mae": fc.walk_forward_mae,
        "walk_forward_rmse": fc.walk_forward_rmse,
        "validation_folds_count": fc.validation_folds_count,
        "min_train_size": min_train_size,
        "forecast_steps": forecast_steps,
        "model_comparison": model_comparison,
        "strategy_note": bundle.strategy_note,
        "warning_message": fc.warning_message,
    }

    limitations = [
        "Future ECB publication dates are unknown due to holidays/non-trading calendars; target_date is preserved as null rather than fabricated.",
        "Walk-forward MAE and RMSE compare candidate models over historical folds and are not an independent unbiased prediction confidence interval.",
        "PersistenceForecaster remains the production default per Phase 2G-2K out-of-sample evidence unless --experimental-best is explicitly supplied.",
    ]
    if horizon > 1:
        limitations.append(
            "Regression models natively predict 1 step ahead only; when experimental multi-step horizon > 1 is requested, steps +2 onward fall back to Persistence carry-forward."
        )

    return _build_success_envelope(
        "forecast",
        observed,
        model_generated=model_generated,
        data_source=backend["ECB_DATA_SOURCE_LABEL"],
        limitations=limitations,
    )


def _parse_csv_scalar(value: str | None) -> float | bool | str | None:
    """Convert numeric or boolean CSV strings cleanly without inventing values."""
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if cleaned == "True":
        return True
    if cleaned == "False":
        return False
    try:
        numeric = float(cleaned)
        if math.isfinite(numeric):
            if numeric.is_integer() and "." not in cleaned and "e" not in cleaned.lower():
                return int(numeric)
            return numeric
    except ValueError:
        pass
    return cleaned


def _format_phase_2g_record(row: dict[str, str]) -> dict[str, Any]:
    """Structure a Phase 2G model comparison CSV row."""
    return {
        "currency_pair": row["Currency pair"],
        "model_name": row["Model name"],
        "number_of_folds": _parse_csv_scalar(row.get("Number of validation folds")),
        "evaluation_metrics": {
            "mae": _parse_csv_scalar(row.get("MAE")),
            "rmse": _parse_csv_scalar(row.get("RMSE")),
        },
        "improvement_relative_to_persistence": {
            "mae_improvement_pct": _parse_csv_scalar(row.get("MAE improvement relative to Persistence (%)")),
            "rmse_improvement_pct": _parse_csv_scalar(row.get("RMSE improvement relative to Persistence (%)")),
        },
    }


def _format_phase_2i_record(row: dict[str, str]) -> dict[str, Any]:
    """Structure a Phase 2I model comparison CSV row."""
    return {
        "currency_pair": row["Currency pair"],
        "model_name": row["Model name"],
        "validation_selected": _parse_csv_scalar(row.get("Validation selected")),
        "number_of_folds": {
            "validation_folds": _parse_csv_scalar(row.get("Validation folds")),
            "test_folds": _parse_csv_scalar(row.get("Test folds")),
        },
        "evaluation_metrics": {
            "validation_mae": _parse_csv_scalar(row.get("Validation MAE")),
            "validation_rmse": _parse_csv_scalar(row.get("Validation RMSE")),
            "test_mae": _parse_csv_scalar(row.get("Test MAE")),
            "test_rmse": _parse_csv_scalar(row.get("Test RMSE")),
        },
        "improvement_relative_to_persistence": {
            "validation_mae_improvement_pct": _parse_csv_scalar(
                row.get("Validation MAE improvement vs Persistence (%)")
            ),
            "validation_rmse_improvement_pct": _parse_csv_scalar(
                row.get("Validation RMSE improvement vs Persistence (%)")
            ),
            "test_mae_improvement_pct": _parse_csv_scalar(
                row.get("Test MAE improvement vs Persistence (%)")
            ),
            "test_rmse_improvement_pct": _parse_csv_scalar(
                row.get("Test RMSE improvement vs Persistence (%)")
            ),
        },
    }


def _format_phase_2k_record(row: dict[str, str]) -> dict[str, Any]:
    """Structure a Phase 2K model comparison CSV row."""
    return {
        "currency_pair": row["Currency pair"],
        "model_name": row["Model name"],
        "family": row.get("Family"),
        "validation_selected": _parse_csv_scalar(row.get("Validation selected")),
        "number_of_folds": {
            "validation_obs": _parse_csv_scalar(row.get("Validation obs")),
            "test_obs": _parse_csv_scalar(row.get("Test obs")),
        },
        "evaluation_metrics": {
            "val_level_mae": _parse_csv_scalar(row.get("Val Level MAE")),
            "val_level_rmse": _parse_csv_scalar(row.get("Val Level RMSE")),
            "val_return_mae": _parse_csv_scalar(row.get("Val Return MAE")),
            "val_return_rmse": _parse_csv_scalar(row.get("Val Return RMSE")),
            "test_level_mae": _parse_csv_scalar(row.get("Test Level MAE")),
            "test_level_rmse": _parse_csv_scalar(row.get("Test Level RMSE")),
            "test_return_mae": _parse_csv_scalar(row.get("Test Return MAE")),
            "test_return_rmse": _parse_csv_scalar(row.get("Test Return RMSE")),
            "test_dm_squared_stat": _parse_csv_scalar(row.get("Test DM Squared Stat")),
            "test_dm_squared_p_two": _parse_csv_scalar(row.get("Test DM Squared p(two)")),
            "test_cw_one_sided_p": _parse_csv_scalar(row.get("Test CW One-Sided p")),
        },
        "improvement_relative_to_persistence": {
            "val_level_mae_vs_persistence_pct": _parse_csv_scalar(
                row.get("Val Level MAE vs Persistence (%)")
            ),
            "val_level_rmse_vs_persistence_pct": _parse_csv_scalar(
                row.get("Val Level RMSE vs Persistence (%)")
            ),
            "test_level_mae_vs_persistence_pct": _parse_csv_scalar(
                row.get("Test Level MAE vs Persistence (%)")
            ),
            "test_level_rmse_vs_persistence_pct": _parse_csv_scalar(
                row.get("Test Level RMSE vs Persistence (%)")
            ),
        },
    }


def _handle_research(
    args: argparse.Namespace,
    backend: dict[str, Any],
    *,
    experiments_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute the `research` command over saved Phase 2G, 2I, and 2K experiment CSVs."""
    benchmarks = backend["load_research_benchmarks"](experiments_dir=experiments_dir)
    if not benchmarks.experiments_available:
        raise backend["EmptyHistoricalDataError"](
            "Saved research benchmark CSV files (Phase 2G, 2I, 2K) were not found."
        )

    pair_filter: str | None = None
    if args.pair is not None:
        src, tgt = _parse_pair_token(args.pair, backend["normalize_currency_code"])
        pair_filter = f"{src}/{tgt}"

    phase_catalog = {
        "2g": (
            "phase_2g",
            "Expanding-window walk-forward validation across 999 ECB daily observations (989 folds, levels).",
            benchmarks.phase_2g_rows,
            _format_phase_2g_record,
        ),
        "2i": (
            "phase_2i",
            "Chronological 70/15/15 split (699 train / 150 validation / 150 untouched test, rolling 1-step levels).",
            benchmarks.phase_2i_rows,
            _format_phase_2i_record,
        ),
        "2k": (
            "phase_2k",
            "Controlled log-return & G10 cross-pair evaluation across 23 candidates (70/15/15 split, DM & CW tests).",
            benchmarks.phase_2k_rows,
            _format_phase_2k_record,
        ),
    }

    selected_keys = ("2g", "2i", "2k") if args.phase == "all" else (args.phase,)
    phases_output: list[dict[str, Any]] = []
    available_pairs: set[str] = set()

    for key in selected_keys:
        phase_id, methodology, raw_rows, formatter = phase_catalog[key]
        if not raw_rows:
            if args.phase != "all":
                raise backend["EmptyHistoricalDataError"](
                    f"Benchmark CSV for phase '{args.phase}' is missing or empty."
                )
            continue

        for row in raw_rows:
            if "Currency pair" in row:
                available_pairs.add(row["Currency pair"])

        filtered_rows = (
            [row for row in raw_rows if row.get("Currency pair") == pair_filter]
            if pair_filter is not None
            else list(raw_rows)
        )
        if not filtered_rows:
            continue

        formatted = [formatter(row) for row in filtered_rows]
        candidate_models = list(dict.fromkeys(rec["model_name"] for rec in formatted))
        phases_output.append(
            {
                "experiment_phase": phase_id,
                "methodology": methodology,
                "candidate_models": candidate_models,
                "records_count": len(formatted),
                "records": formatted,
            }
        )

    if not phases_output:
        if pair_filter is not None:
            known = ", ".join(sorted(available_pairs)) if available_pairs else "none"
            raise CliArgumentError(
                f"No saved research records found for pair '{pair_filter}'. Recorded benchmark pairs: {known}."
            )
        raise backend["EmptyHistoricalDataError"](
            "No saved research records available for the requested phase."
        )

    observed = {
        "requested_phase": args.phase,
        "pair_filter": pair_filter,
        "production_default_model": "PersistenceForecaster",
        "production_default_rationale": (
            "PersistenceForecaster remains the production default across Phases 2G, 2I, and 2K: "
            "(1) Phase 2G walk-forward OLS/Ridge trailed Persistence by 1.45%-4.38% MAE; "
            "(2) Phase 2I untouched test showed USD/INR validation selection overfit (-3.12% MAE) and GBP/USD RMSE gains were negligible (+0.0005%); "
            "(3) Phase 2K evaluated 23 log-return, shrinkage, and G10 cross-pair models and 0/3 pairs met the pre-committed >=2.0% MAE and >=0.5% RMSE (p < 0.05) threshold."
        ),
        "phases": phases_output,
    }
    return _build_success_envelope(
        "research",
        observed,
        model_generated=None,
        data_source="Saved Phase 2G/2I/2K evaluation artifacts (origin: Frankfurter ECB daily reference rates)",
        limitations=(
            "Research figures are read strictly from frozen empirical evaluation CSVs and reflect historical windows (2023-01-02 to 2026-11-27).",
        ),
    )


def build_parser() -> _JsonArgumentParser:
    """Construct the CLI argument parser for all five agent subcommands."""
    parser = _JsonArgumentParser(
        prog="currency_cli.py",
        description=(
            "Headless JSON CLI for Currency Intelligence Agent. "
            "Exposes ECB reference-rate conversion, history, comparison, walk-forward forecasting, and research benchmarks."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    convert_parser = subparsers.add_parser(
        "convert",
        help="Convert a monetary amount using the latest ECB daily reference rate.",
    )
    convert_parser.add_argument("--amount", required=True, help="Non-negative finite numeric amount to convert.")
    convert_parser.add_argument("--base", required=True, help="Three-letter ISO base currency code (e.g. EUR).")
    convert_parser.add_argument("--target", required=True, help="Three-letter ISO target currency code (e.g. USD).")

    history_parser = subparsers.add_parser(
        "history",
        help="Analyze historical ECB exchange rates, summary statistics, trend, and daily volatility.",
    )
    history_parser.add_argument("--base", required=True, help="Three-letter ISO base currency code.")
    history_parser.add_argument("--target", required=True, help="Three-letter ISO target currency code.")
    history_parser.add_argument("--days", type=int, default=None, help="Lookback window in calendar days (default: 90).")
    history_parser.add_argument("--start", default=None, help="Start date in strict YYYY-MM-DD format.")
    history_parser.add_argument("--end", default=None, help="End date in strict YYYY-MM-DD format (default: today UTC).")
    history_parser.add_argument(
        "--include-series",
        action="store_true",
        help="Include individual dated observations in `observed.series`.",
    )

    compare_parser = subparsers.add_parser(
        "compare",
        help="Compare multiple currency pairs via normalized history summary or 14-day watchlist.",
    )
    compare_parser.add_argument(
        "--pairs",
        nargs="+",
        default=None,
        help="Currency pairs in BASE/TARGET format (default: EUR/USD USD/INR GBP/USD).",
    )
    compare_parser.add_argument(
        "--mode",
        choices=("summary", "watchlist"),
        default="summary",
        help="Comparison mode: historical normalized `summary` or snapshot `watchlist`.",
    )
    compare_parser.add_argument(
        "--days",
        type=int,
        default=None,
        help="Lookback window in calendar days for `--mode summary` (default: 90).",
    )
    compare_parser.add_argument("--start", default=None, help="Start date in strict YYYY-MM-DD format (`summary` mode).")
    compare_parser.add_argument("--end", default=None, help="End or reference date in strict YYYY-MM-DD format.")

    forecast_parser = subparsers.add_parser(
        "forecast",
        help="Run walk-forward comparison and generate next-observation forecast (Persistence default).",
    )
    forecast_parser.add_argument("--base", required=True, help="Three-letter ISO base currency code.")
    forecast_parser.add_argument("--target", required=True, help="Three-letter ISO target currency code.")
    forecast_parser.add_argument(
        "--days",
        type=int,
        default=None,
        help="Historical lookback window in calendar days (default: 180).",
    )
    forecast_parser.add_argument(
        "--end",
        default=None,
        help="Forecast origin upper-bound date in strict YYYY-MM-DD format (default: today UTC).",
    )
    forecast_parser.add_argument(
        "--horizon",
        type=int,
        default=1,
        help="Forecast steps ahead (1 to 5; default: 1).",
    )
    forecast_parser.add_argument(
        "--min-train-size",
        type=int,
        default=10,
        help="Minimum initial training observations for walk-forward folds (>= 10; default: 10).",
    )
    forecast_parser.add_argument(
        "--experimental-best",
        action="store_true",
        help="Explicitly override PersistenceForecaster default with the lowest in-window MAE candidate.",
    )

    research_parser = subparsers.add_parser(
        "research",
        help="Retrieve empirical Phase 2G, 2I, and 2K evaluation benchmarks from saved CSVs.",
    )
    research_parser.add_argument(
        "--phase",
        choices=("2g", "2i", "2k", "all"),
        default="all",
        help="Experiment phase to query (`2g`, `2i`, `2k`, or `all`; default: `all`).",
    )
    research_parser.add_argument(
        "--pair",
        default=None,
        help="Optional pair filter in BASE/TARGET format (e.g. EUR/USD).",
    )

    return parser


def _detect_command_hint(argv: Sequence[str]) -> str | None:
    """Best-effort detection of subcommand name from argv when argparse fails."""
    for token in argv:
        if token in VALID_COMMANDS:
            return token
    return None


def _dispatch(
    args: argparse.Namespace,
    service: Any,
    backend: dict[str, Any],
    *,
    experiments_dir: Path | None = None,
) -> dict[str, Any]:
    """Route parsed CLI arguments to the corresponding backend handler."""
    if args.command == "convert":
        return _handle_convert(args, service, backend)
    if args.command == "history":
        return _handle_history(args, service, backend)
    if args.command == "compare":
        return _handle_compare(args, service, backend)
    if args.command == "forecast":
        return _handle_forecast(args, service, backend)
    if args.command == "research":
        return _handle_research(args, backend, experiments_dir=experiments_dir)
    raise CliArgumentError(f"Unsupported command '{args.command}'.")


def run_cli(
    argv: Sequence[str] | None = None,
    *,
    service: Any | None = None,
    experiments_dir: Path | None = None,
    stdout: TextIO | None = None,
) -> int:
    """Execute the Currency Intelligence CLI and write a JSON envelope to stdout."""
    out_stream = stdout if stdout is not None else sys.stdout
    raw_args = list(argv) if argv is not None else sys.argv[1:]
    parser = build_parser()
    command_hint = _detect_command_hint(raw_args)

    backend: dict[str, Any] | None = None
    try:
        args = parser.parse_args(raw_args)
        command_hint = args.command
        backend = _load_backend()
        active_service = service if service is not None else backend["CurrencyDashboardService"]()
        payload = _dispatch(args, active_service, backend, experiments_dir=experiments_dir)
        out_stream.write(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        return EXIT_SUCCESS
    except SystemExit as exc:
        # Preserve clean exit 0 for --help/-h without altering help output.
        code = exc.code if isinstance(exc.code, int) else EXIT_UNEXPECTED_ERROR
        return code
    except CliArgumentError as exc:
        error_payload = _build_error_envelope(
            command_hint,
            error_code="INVALID_ARGUMENT",
            error_type=type(exc).__name__,
            message=str(exc),
            exit_code=EXIT_INVALID_ARGUMENT,
        )
        out_stream.write(json.dumps(error_payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        return EXIT_INVALID_ARGUMENT
    except Exception as exc:  # noqa: BLE001  # Ensure unexpected errors emit JSON rather than tracebacks.
        if backend is None:
            exit_code, error_code = EXIT_UNEXPECTED_ERROR, "UNEXPECTED_ERROR"
        else:
            exit_code, error_code = _classify_exception(exc, backend)
        error_payload = _build_error_envelope(
            command_hint,
            error_code=error_code,
            error_type=type(exc).__name__,
            message=str(exc),
            exit_code=exit_code,
        )
        out_stream.write(json.dumps(error_payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        return exit_code


def main() -> int:
    """Process CLI entrypoint."""
    return run_cli()


if __name__ == "__main__":
    raise SystemExit(main())
