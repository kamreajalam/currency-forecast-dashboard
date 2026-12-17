"""Shared CLI constants, bootstrapper, envelopes, exception mapping, and parsers."""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, NoReturn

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


def _resolve_backend_root(scripts_dir: Path | None = None) -> Path | None:
    """Identify backend root for standalone bundle mode first, then repository mode."""
    base_scripts_dir = scripts_dir.resolve() if scripts_dir is not None else Path(__file__).resolve().parent

    # 1. Standalone bundle mode: `scripts/_backend/src/core/intelligence.py`
    bundle_root = base_scripts_dir / "_backend"
    if (bundle_root / "src" / "core" / "intelligence.py").is_file():
        return bundle_root

    # 2. Repository mode: ancestor folders or current working directory
    candidates = [base_scripts_dir.parents[idx] for idx in range(len(base_scripts_dir.parents))]
    candidates.append(Path.cwd().resolve())
    for candidate in candidates:
        if (candidate / "src" / "core" / "intelligence.py").is_file():
            return candidate

    return None


def _bootstrap_project_root(scripts_dir: Path | None = None) -> Path | None:
    """Ensure the detected backend root is present at the front of `sys.path`."""
    backend_root = _resolve_backend_root(scripts_dir=scripts_dir)
    if backend_root is None:
        return None
    root_str = str(backend_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return backend_root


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
