"""Interactive chart and table builders for the Currency Intelligence Dashboard."""

from __future__ import annotations

from typing import Any

from src.core.history import HistoricalRateSeries
from src.ml.walk_forward import WalkForwardComparison
from src.ui.dashboard_service import ForecastStepPoint


def build_historical_chart_rows(
    series: HistoricalRateSeries,
    average_rate: float,
) -> list[dict[str, Any]]:
    """Build row records for the interactive historical exchange-rate chart."""
    return [
        {
            "date": obs.date.isoformat(),
            "rate": obs.rate,
            "average": average_rate,
            "series": "ECB Reference Rate",
        }
        for obs in series.observations
    ]


def build_historical_table_rows(series: HistoricalRateSeries) -> list[dict[str, Any]]:
    """Build reverse-chronological rows with daily rate deltas for table display."""
    rows: list[dict[str, Any]] = []
    observations = series.observations
    for idx in range(len(observations) - 1, -1, -1):
        obs = observations[idx]
        prev_rate = observations[idx - 1].rate if idx > 0 else None
        change = (obs.rate - prev_rate) if prev_rate is not None else None
        pct_change = ((change / prev_rate) * 100.0) if (change is not None and prev_rate is not None) else None
        rows.append(
            {
                "Date": obs.date.isoformat(),
                "Exchange Rate": round(obs.rate, 6),
                "Daily Change": round(change, 6) if change is not None else None,
                "Daily Change (%)": round(pct_change, 4) if pct_change is not None else None,
            }
        )
    return rows


def build_historical_vega_spec(
    pair_label: str,
    min_rate: float,
    max_rate: float,
) -> dict[str, Any]:
    """Return a Vega-Lite specification for the historical exchange-rate trend chart."""
    span = max_rate - min_rate
    pad = span * 0.12 if span > 0 else max(min_rate * 0.01, 1e-4)
    y_min = max(0.0, min_rate - pad)
    y_max = max_rate + pad

    return {
        "title": f"{pair_label} Historical ECB Reference Rates",
        "width": "container",
        "height": 340,
        "layer": [
            {
                "mark": {
                    "type": "area",
                    "line": {"color": "#2563eb", "strokeWidth": 2.2},
                    "color": {
                        "x1": 1,
                        "y1": 1,
                        "x2": 1,
                        "y2": 0,
                        "gradient": "linear",
                        "stops": [
                            {"offset": 0, "color": "rgba(37, 99, 235, 0.03)"},
                            {"offset": 1, "color": "rgba(37, 99, 235, 0.20)"},
                        ],
                    },
                    "point": {"filled": True, "size": 28, "color": "#2563eb"},
                },
                "encoding": {
                    "x": {
                        "field": "date",
                        "type": "temporal",
                        "title": "ECB Observation Date",
                        "axis": {"format": "%b %d", "labelAngle": -25},
                    },
                    "y": {
                        "field": "rate",
                        "type": "quantitative",
                        "title": f"Rate ({pair_label})",
                        "scale": {"domain": [y_min, y_max]},
                    },
                    "tooltip": [
                        {"field": "date", "type": "temporal", "title": "Date", "format": "%Y-%m-%d"},
                        {"field": "rate", "type": "quantitative", "title": "Rate", "format": ".6f"},
                        {"field": "average", "type": "quantitative", "title": "Period Avg", "format": ".6f"},
                    ],
                },
            },
            {
                "mark": {"type": "rule", "color": "#64748b", "strokeDash": [6, 4], "strokeWidth": 1.5},
                "encoding": {
                    "y": {"field": "average", "type": "quantitative"},
                    "tooltip": [
                        {"field": "average", "type": "quantitative", "title": "Period Average", "format": ".6f"}
                    ],
                },
            },
        ],
    }


def build_forecast_chart_rows(
    series: HistoricalRateSeries,
    horizon_steps: tuple[ForecastStepPoint, ...],
    tail_points: int = 30,
) -> list[dict[str, Any]]:
    """Combine trailing historical observations and forecast steps without fake future dates."""
    if tail_points < 1:
        raise ValueError("tail_points must be >= 1.")

    trailing = series.observations[-tail_points:]
    rows: list[dict[str, Any]] = []
    order_idx = 0

    for obs in trailing:
        rows.append(
            {
                "order": order_idx,
                "label": obs.date.isoformat(),
                "rate": obs.rate,
                "series": "Historical Reference Rate",
                "model": "ECB Fixing",
            }
        )
        order_idx += 1

    # Anchor forecast line at the last historical observation so the transition is continuous
    origin_obs = trailing[-1]
    rows.append(
        {
            "order": order_idx - 1,
            "label": origin_obs.date.isoformat(),
            "rate": origin_obs.rate,
            "series": "Model-Generated Forecast",
            "model": horizon_steps[0].model_name if horizon_steps else "Forecast",
        }
    )

    for step_point in horizon_steps:
        rows.append(
            {
                "order": order_idx,
                "label": f"+{step_point.step}",
                "rate": step_point.predicted_rate,
                "series": "Model-Generated Forecast",
                "model": step_point.model_name,
            }
        )
        order_idx += 1

    return rows


def build_forecast_vega_spec(
    pair_label: str,
    model_name: str,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Return a Vega-Lite specification distinguishing historical rates from forecasts."""
    rates = [float(r["rate"]) for r in rows]
    min_rate = min(rates)
    max_rate = max(rates)
    span = max_rate - min_rate
    pad = span * 0.20 if span > 0 else max(min_rate * 0.005, 1e-4)

    return {
        "title": f"{pair_label} Recent History & {model_name} Forecast",
        "width": "container",
        "height": 340,
        "mark": {"type": "line", "point": True, "strokeWidth": 2.4},
        "encoding": {
            "x": {
                "field": "label",
                "type": "ordinal",
                "sort": {"field": "order"},
                "title": "Observation Date / Next ECB Step (+k)",
                "axis": {"labelAngle": -35},
            },
            "y": {
                "field": "rate",
                "type": "quantitative",
                "title": f"Rate ({pair_label})",
                "scale": {"domain": [max(0.0, min_rate - pad), max_rate + pad]},
            },
            "color": {
                "field": "series",
                "type": "nominal",
                "title": "Series Type",
                "scale": {
                    "domain": ["Historical Reference Rate", "Model-Generated Forecast"],
                    "range": ["#2563eb", "#d97706"],
                },
            },
            "strokeDash": {
                "field": "series",
                "type": "nominal",
                "scale": {
                    "domain": ["Historical Reference Rate", "Model-Generated Forecast"],
                    "range": [[1, 0], [6, 4]],
                },
            },
            "tooltip": [
                {"field": "label", "type": "nominal", "title": "Observation / Step"},
                {"field": "series", "type": "nominal", "title": "Type"},
                {"field": "model", "type": "nominal", "title": "Source / Model"},
                {"field": "rate", "type": "quantitative", "title": "Rate", "format": ".6f"},
            ],
        },
    }


def build_comparison_table_rows(
    comparison: WalkForwardComparison,
    active_model_name: str,
    production_model_name: str = "PersistenceForecaster",
) -> list[dict[str, Any]]:
    """Format WalkForwardComparison metrics with relative MAE vs Persistence."""
    persistence_res = None
    for res in comparison.model_results:
        if res.model_name == production_model_name:
            persistence_res = res
            break

    rows: list[dict[str, Any]] = []
    for item in comparison.summary():
        name = str(item["model_name"])
        mae = float(item["mae"])
        rmse = float(item["rmse"])
        folds_count = int(item["folds_count"])

        if persistence_res is not None and persistence_res.mae > 0.0:
            mae_vs_pers: float | None = ((persistence_res.mae - mae) / persistence_res.mae) * 100.0
        else:
            mae_vs_pers = None

        role = []
        if name == production_model_name:
            role.append("Production Default")
        if name == comparison.best_model_by_mae:
            role.append("Lowest Window MAE")
        if name == active_model_name:
            role.append("Active Forecast")

        rows.append(
            {
                "Model": name,
                "Walk-Forward MAE": round(mae, 6),
                "Walk-Forward RMSE": round(rmse, 6),
                "MAE vs Persistence (%)": round(mae_vs_pers, 2) if mae_vs_pers is not None else None,
                "Folds": folds_count,
                "Status": " | ".join(role) if role else "Benchmark Candidate",
            }
        )
    return rows


def build_mae_bar_vega_spec(pair_label: str) -> dict[str, Any]:
    """Return a horizontal bar chart spec comparing candidate model walk-forward MAE."""
    return {
        "title": f"{pair_label} Walk-Forward MAE Comparison (Lower is Better)",
        "width": "container",
        "height": 230,
        "mark": {"type": "bar", "cornerRadiusEnd": 4},
        "encoding": {
            "y": {
                "field": "Model",
                "type": "nominal",
                "sort": "x",
                "title": None,
            },
            "x": {
                "field": "Walk-Forward MAE",
                "type": "quantitative",
                "title": "Walk-Forward Mean Absolute Error (MAE)",
            },
            "color": {
                "condition": {
                    "test": "datum.Model === 'PersistenceForecaster'",
                    "value": "#2563eb",
                },
                "value": "#94a3b8",
            },
            "tooltip": [
                {"field": "Model", "type": "nominal"},
                {"field": "Walk-Forward MAE", "type": "quantitative", "format": ".6f"},
                {"field": "Walk-Forward RMSE", "type": "quantitative", "format": ".6f"},
                {"field": "Folds", "type": "quantitative"},
            ],
        },
    }
