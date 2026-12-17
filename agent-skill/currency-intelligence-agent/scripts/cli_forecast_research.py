"""CLI command handlers for walk-forward forecasting and saved empirical research benchmarks."""

from __future__ import annotations

import argparse
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from cli_common import (
    CliArgumentError,
    _build_success_envelope,
    _parse_iso_date,
    _parse_pair_token,
    _parse_positive_int,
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
