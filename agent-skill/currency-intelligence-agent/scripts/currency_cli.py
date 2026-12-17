"""Canonical executable entrypoint for the headless Currency Intelligence Agent CLI.

Coordinates argument parsing, subcommand dispatch, JSON output formatting, and
backward-compatible symbol exports while delegating handler and shared helper logic
to sibling modules (`cli_common`, `cli_market_handlers`, `cli_forecast_research`).
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

if TYPE_CHECKING:
    from cli_common import (
        DEFAULT_DATA_SOURCE,
        DEFAULT_RATE_TYPE,
        ECB_LIMITATIONS,
        EXIT_API_ERROR,
        EXIT_INSUFFICIENT_DATA,
        EXIT_INVALID_ARGUMENT,
        EXIT_INVALID_CURRENCY,
        EXIT_SUCCESS,
        EXIT_UNEXPECTED_ERROR,
        SCHEMA_VERSION,
        VALID_COMMANDS,
        CliArgumentError,
        _bootstrap_project_root,
        _build_error_envelope,
        _build_success_envelope,
        _classify_exception,
        _JsonArgumentParser,
        _load_backend,
        _resolve_backend_root,
    )
    from cli_forecast_research import _handle_forecast, _handle_research
    from cli_market_handlers import _handle_compare, _handle_convert, _handle_history

_COMPAT_EXPORT_MAP: dict[str, str] = {
    "DEFAULT_DATA_SOURCE": "cli_common",
    "DEFAULT_RATE_TYPE": "cli_common",
    "ECB_LIMITATIONS": "cli_common",
    "EXIT_API_ERROR": "cli_common",
    "EXIT_INSUFFICIENT_DATA": "cli_common",
    "EXIT_INVALID_ARGUMENT": "cli_common",
    "EXIT_INVALID_CURRENCY": "cli_common",
    "EXIT_SUCCESS": "cli_common",
    "EXIT_UNEXPECTED_ERROR": "cli_common",
    "SCHEMA_VERSION": "cli_common",
    "VALID_COMMANDS": "cli_common",
    "CliArgumentError": "cli_common",
    "_JsonArgumentParser": "cli_common",
    "_bootstrap_project_root": "cli_common",
    "_build_error_envelope": "cli_common",
    "_build_success_envelope": "cli_common",
    "_classify_exception": "cli_common",
    "_load_backend": "cli_common",
    "_resolve_backend_root": "cli_common",
    "_handle_compare": "cli_market_handlers",
    "_handle_convert": "cli_market_handlers",
    "_handle_history": "cli_market_handlers",
    "_handle_forecast": "cli_forecast_research",
    "_handle_research": "cli_forecast_research",
}

__all__ = [
    "DEFAULT_DATA_SOURCE",
    "DEFAULT_RATE_TYPE",
    "ECB_LIMITATIONS",
    "EXIT_API_ERROR",
    "EXIT_INSUFFICIENT_DATA",
    "EXIT_INVALID_ARGUMENT",
    "EXIT_INVALID_CURRENCY",
    "EXIT_SUCCESS",
    "EXIT_UNEXPECTED_ERROR",
    "SCHEMA_VERSION",
    "VALID_COMMANDS",
    "CliArgumentError",
    "_JsonArgumentParser",
    "_bootstrap_project_root",
    "_build_error_envelope",
    "_build_success_envelope",
    "_classify_exception",
    "_handle_compare",
    "_handle_convert",
    "_handle_forecast",
    "_handle_history",
    "_handle_research",
    "_load_backend",
    "_resolve_backend_root",
    "build_parser",
    "main",
    "run_cli",
]


def _ensure_scripts_dir_on_path() -> None:
    """Ensure the `scripts/` directory is importable even under file-path imports."""
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)


def _load_cli_modules() -> tuple[Any, Any, Any]:
    """Import sibling CLI helper modules after ensuring `scripts/` is on `sys.path`."""
    _ensure_scripts_dir_on_path()
    common = importlib.import_module("cli_common")
    market = importlib.import_module("cli_market_handlers")
    forecast_research = importlib.import_module("cli_forecast_research")
    return common, market, forecast_research


def __getattr__(name: str) -> Any:
    """Lazily resolve re-exported constants, helpers, and handlers for compatibility."""
    module_name = _COMPAT_EXPORT_MAP.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    _ensure_scripts_dir_on_path()
    module = importlib.import_module(module_name)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Return sorted list of public and compatibility attributes."""
    return sorted(__all__)


def build_parser() -> _JsonArgumentParser:
    """Construct the CLI argument parser for all five agent subcommands."""
    common, _, _ = _load_cli_modules()
    parser: _JsonArgumentParser = common._JsonArgumentParser(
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


def _detect_command_hint(argv: Sequence[str], valid_commands: Sequence[str]) -> str | None:
    """Best-effort detection of subcommand name from argv when argparse fails."""
    for token in argv:
        if token in valid_commands:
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
    common, market, forecast_research = _load_cli_modules()
    if args.command == "convert":
        return market._handle_convert(args, service, backend)
    if args.command == "history":
        return market._handle_history(args, service, backend)
    if args.command == "compare":
        return market._handle_compare(args, service, backend)
    if args.command == "forecast":
        return forecast_research._handle_forecast(args, service, backend)
    if args.command == "research":
        return forecast_research._handle_research(args, backend, experiments_dir=experiments_dir)
    raise common.CliArgumentError(f"Unsupported command '{args.command}'.")


def run_cli(
    argv: Sequence[str] | None = None,
    *,
    service: Any | None = None,
    experiments_dir: Path | None = None,
    stdout: TextIO | None = None,
) -> int:
    """Execute the Currency Intelligence CLI and write a JSON envelope to stdout."""
    common, _, _ = _load_cli_modules()
    out_stream = stdout if stdout is not None else sys.stdout
    raw_args = list(argv) if argv is not None else sys.argv[1:]
    parser = build_parser()
    command_hint = _detect_command_hint(raw_args, common.VALID_COMMANDS)

    backend: dict[str, Any] | None = None
    try:
        args = parser.parse_args(raw_args)
        command_hint = args.command
        backend = common._load_backend()
        active_service = service if service is not None else backend["CurrencyDashboardService"]()
        payload = _dispatch(args, active_service, backend, experiments_dir=experiments_dir)
        out_stream.write(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        return common.EXIT_SUCCESS
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else common.EXIT_UNEXPECTED_ERROR
        return code
    except common.CliArgumentError as exc:
        error_payload = common._build_error_envelope(
            command_hint,
            error_code="INVALID_ARGUMENT",
            error_type=type(exc).__name__,
            message=str(exc),
            exit_code=common.EXIT_INVALID_ARGUMENT,
        )
        out_stream.write(json.dumps(error_payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        return common.EXIT_INVALID_ARGUMENT
    except Exception as exc:  # noqa: BLE001  # Ensure unexpected errors emit JSON rather than tracebacks.
        if backend is None:
            exit_code, error_code = common.EXIT_UNEXPECTED_ERROR, "UNEXPECTED_ERROR"
        else:
            exit_code, error_code = common._classify_exception(exc, backend)
        error_payload = common._build_error_envelope(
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
