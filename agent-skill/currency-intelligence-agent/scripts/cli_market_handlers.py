"""CLI command handlers for currency conversion, historical analysis, and pair comparisons."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from typing import Any, NoReturn

from cli_common import (
    CliArgumentError,
    _build_success_envelope,
    _parse_finite_float,
    _parse_iso_date,
    _parse_pairs_list,
    _resolve_date_window,
)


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
