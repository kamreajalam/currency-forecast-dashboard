"""Dark-themed interactive Vega-Lite chart and table builders for Currency Intelligence."""

from __future__ import annotations

from typing import Any

from src.core.history import HistoricalRateSeries
from src.ml.walk_forward import WalkForwardComparison
from src.ui.dashboard_service import ForecastStepPoint, WatchlistItem


def compute_axis_rate_format(min_rate: float, max_rate: float) -> str:
    """Choose consistent decimal precision for FX Y-axis labels across rate magnitudes."""
    span = abs(max_rate - min_rate)
    if max_rate >= 50.0:
        if span >= 2.0:
            return ".2f"
        if span >= 0.25:
            return ".3f"
        return ".4f"
    if min_rate >= 0.1:
        if span >= 0.025:
            return ".3f"
        if span >= 0.005:
            return ".4f"
        return ".5f"
    return ".5f" if span >= 0.0005 else ".6f"


def _dark_terminal_vega_config() -> dict[str, Any]:
    """Return consistent dark fintech Vega-Lite styling with generous label padding."""
    return {
        "background": "transparent",
        "view": {"stroke": "transparent"},
        "title": {
            "color": "#F1F5F9",
            "fontSize": 14,
            "fontWeight": 600,
            "anchor": "start",
            "offset": 12,
        },
        "axis": {
            "grid": True,
            "gridColor": "#1E293B",
            "gridOpacity": 0.85,
            "domainColor": "#334155",
            "tickColor": "#334155",
            "labelColor": "#CBD5E1",
            "titleColor": "#94A3B8",
            "labelFontSize": 11,
            "titleFontSize": 11,
            "labelPadding": 8,
            "titlePadding": 12,
        },
        "axisY": {
            "labelLimit": 140,
            "titlePadding": 14,
            "tickCount": 6,
        },
        "axisX": {
            "labelLimit": 140,
            "titlePadding": 10,
        },
        "legend": {
            "labelColor": "#CBD5E1",
            "titleColor": "#94A3B8",
            "labelFontSize": 11,
            "titleFontSize": 11,
            "orient": "top",
            "direction": "horizontal",
        },
    }


def _chart_layout_box(height: int) -> dict[str, Any]:
    """Return responsive container sizing and safe padding preventing Y-axis clipping."""
    return {
        "width": "container",
        "height": height,
        "autosize": {"type": "fit", "contains": "padding"},
        "padding": {"left": 18, "right": 14, "top": 12, "bottom": 12},
    }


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
        pct_change = (
            ((change / prev_rate) * 100.0)
            if (change is not None and prev_rate is not None)
            else None
        )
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
    height: int = 350,
) -> dict[str, Any]:
    """Return a dark-terminal Vega-Lite specification for the historical rate trend chart."""
    span = max_rate - min_rate
    pad = span * 0.14 if span > 0 else max(min_rate * 0.01, 1e-4)
    y_min = max(0.0, min_rate - pad)
    y_max = max_rate + pad
    y_fmt = compute_axis_rate_format(y_min, y_max)

    return {
        "title": f"{pair_label} — Observed ECB Reference Rate History",
        **_chart_layout_box(height),
        "config": _dark_terminal_vega_config(),
        "layer": [
            {
                "mark": {
                    "type": "area",
                    "line": {"color": "#38BDF8", "strokeWidth": 2.4},
                    "color": {
                        "x1": 1,
                        "y1": 1,
                        "x2": 1,
                        "y2": 0,
                        "gradient": "linear",
                        "stops": [
                            {"offset": 0, "color": "rgba(56, 189, 248, 0.02)"},
                            {"offset": 1, "color": "rgba(56, 189, 248, 0.24)"},
                        ],
                    },
                    "point": {"filled": True, "size": 30, "color": "#38BDF8"},
                },
                "encoding": {
                    "x": {
                        "field": "date",
                        "type": "temporal",
                        "title": "ECB Observation Date",
                        "axis": {"format": "%b %d", "labelAngle": -20},
                    },
                    "y": {
                        "field": "rate",
                        "type": "quantitative",
                        "title": f"Rate ({pair_label})",
                        "axis": {"format": y_fmt, "tickCount": 6, "labelLimit": 140},
                        "scale": {"domain": [y_min, y_max], "nice": False},
                    },
                    "tooltip": [
                        {"field": "date", "type": "temporal", "title": "Observation Date", "format": "%Y-%m-%d"},
                        {"field": "series", "type": "nominal", "title": "Series"},
                        {"field": "rate", "type": "quantitative", "title": "Reference Rate", "format": ".6f"},
                        {"field": "average", "type": "quantitative", "title": "Period Avg", "format": ".6f"},
                    ],
                },
            },
            {
                "mark": {"type": "rule", "color": "#10B981", "strokeDash": [6, 4], "strokeWidth": 1.6},
                "encoding": {
                    "y": {
                        "field": "average",
                        "type": "quantitative",
                        "scale": {"domain": [y_min, y_max], "nice": False},
                    },
                    "tooltip": [
                        {"field": "average", "type": "quantitative", "title": "Period Mean", "format": ".6f"}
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
    height: int = 320,
) -> dict[str, Any]:
    """Return a dark Vega-Lite spec distinguishing historical rates from forecasts."""
    rates = [float(r["rate"]) for r in rows] if rows else [0.0, 1.0]
    min_rate = min(rates)
    max_rate = max(rates)
    span = max_rate - min_rate
    pad = span * 0.20 if span > 0 else max(min_rate * 0.005, 1e-4)
    y_min = max(0.0, min_rate - pad)
    y_max = max_rate + pad
    y_fmt = compute_axis_rate_format(y_min, y_max)

    return {
        "title": f"{pair_label} — Recent History vs {model_name} Forecast",
        **_chart_layout_box(height),
        "config": _dark_terminal_vega_config(),
        "mark": {"type": "line", "point": {"filled": True, "size": 45}, "strokeWidth": 2.4},
        "encoding": {
            "x": {
                "field": "label",
                "type": "ordinal",
                "sort": {"field": "order"},
                "title": "Observation Date / Forecast Step (+k ECB Day)",
                "axis": {"labelAngle": -35},
            },
            "y": {
                "field": "rate",
                "type": "quantitative",
                "title": f"Rate ({pair_label})",
                "axis": {"format": y_fmt, "tickCount": 6, "labelLimit": 140},
                "scale": {"domain": [y_min, y_max], "nice": False},
            },
            "color": {
                "field": "series",
                "type": "nominal",
                "title": "Series",
                "scale": {
                    "domain": ["Historical Reference Rate", "Model-Generated Forecast"],
                    "range": ["#38BDF8", "#F59E0B"],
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
                {"field": "series", "type": "nominal", "title": "Series Type"},
                {"field": "model", "type": "nominal", "title": "Source / Model"},
                {"field": "rate", "type": "quantitative", "title": "Rate", "format": ".6f"},
            ],
        },
    }


def build_actual_vs_predicted_rows(
    comparison: WalkForwardComparison,
    model_name: str,
    max_points: int = 90,
) -> list[dict[str, Any]]:
    """Build out-of-sample actual vs predicted series from recorded WalkForwardComparison folds."""
    if max_points < 1:
        raise ValueError("max_points must be >= 1.")

    model_res = comparison.get_result(model_name)
    folds = model_res.folds[-max_points:]
    rows: list[dict[str, Any]] = []
    for fold in folds:
        date_str = fold.target_date.isoformat()
        rows.append(
            {
                "date": date_str,
                "rate": fold.actual_rate,
                "series": "Actual Observed Rate",
                "error": fold.absolute_error,
            }
        )
        rows.append(
            {
                "date": date_str,
                "rate": fold.predicted_rate,
                "series": "Predicted Rate",
                "error": fold.absolute_error,
            }
        )
    return rows


def build_actual_vs_predicted_vega_spec(
    pair_label: str,
    model_name: str,
    rows: list[dict[str, Any]],
    height: int = 320,
) -> dict[str, Any]:
    """Return dark Vega-Lite chart spec comparing walk-forward actual vs predicted rates."""
    rates = [float(r["rate"]) for r in rows] if rows else [0.0, 1.0]
    min_rate = min(rates)
    max_rate = max(rates)
    span = max_rate - min_rate
    pad = span * 0.14 if span > 0 else max(min_rate * 0.005, 1e-4)
    y_min = max(0.0, min_rate - pad)
    y_max = max_rate + pad
    y_fmt = compute_axis_rate_format(y_min, y_max)

    return {
        "title": f"{pair_label} — Out-of-Sample Actual vs Predicted ({model_name})",
        **_chart_layout_box(height),
        "config": _dark_terminal_vega_config(),
        "mark": {"type": "line", "point": {"size": 24}, "strokeWidth": 2.2},
        "encoding": {
            "x": {
                "field": "date",
                "type": "temporal",
                "title": "Walk-Forward Target Date",
                "axis": {"format": "%b %d", "labelAngle": -20},
            },
            "y": {
                "field": "rate",
                "type": "quantitative",
                "title": f"Rate ({pair_label})",
                "axis": {"format": y_fmt, "tickCount": 6, "labelLimit": 140},
                "scale": {"domain": [y_min, y_max], "nice": False},
            },
            "color": {
                "field": "series",
                "type": "nominal",
                "title": "Series",
                "scale": {
                    "domain": ["Actual Observed Rate", "Predicted Rate"],
                    "range": ["#38BDF8", "#F59E0B"],
                },
            },
            "strokeDash": {
                "field": "series",
                "type": "nominal",
                "scale": {
                    "domain": ["Actual Observed Rate", "Predicted Rate"],
                    "range": [[1, 0], [5, 4]],
                },
            },
            "tooltip": [
                {"field": "date", "type": "temporal", "title": "Target Date", "format": "%Y-%m-%d"},
                {"field": "series", "type": "nominal", "title": "Series"},
                {"field": "rate", "type": "quantitative", "title": "Rate", "format": ".6f"},
                {"field": "error", "type": "quantitative", "title": "Abs Error", "format": ".6f"},
            ],
        },
    }


def build_multi_pair_chart_rows(
    series_list: tuple[HistoricalRateSeries, ...],
) -> list[dict[str, Any]]:
    """Normalize multiple exchange-rate series to Base=100 for side-by-side comparison."""
    rows: list[dict[str, Any]] = []
    for series in series_list:
        if len(series) == 0:
            continue
        pair_label = f"{series.source_currency}/{series.target_currency}"
        base_rate = series.observations[0].rate
        for obs in series.observations:
            indexed = (obs.rate / base_rate) * 100.0
            pct_change = ((obs.rate - base_rate) / base_rate) * 100.0
            rows.append(
                {
                    "date": obs.date.isoformat(),
                    "pair": pair_label,
                    "indexed_rate": indexed,
                    "pct_change": pct_change,
                    "raw_rate": obs.rate,
                }
            )
    return rows


def build_multi_pair_vega_spec(
    rows: list[dict[str, Any]] | None = None,
    height: int = 310,
) -> dict[str, Any]:
    """Return compact dark Vega-Lite comparison spec normalizing pairs to Base=100."""
    if rows:
        vals = [float(r["indexed_rate"]) for r in rows] + [100.0]
        min_idx = min(vals)
        max_idx = max(vals)
        span = max_idx - min_idx
        pad = span * 0.14 if span > 0 else 1.0
        y_domain = [round(min_idx - pad, 3), round(max_idx + pad, 3)]
    else:
        y_domain = [95.0, 105.0]

    return {
        "title": "Cross-Pair Relative Performance (Normalized Index = 100 at Window Start)",
        **_chart_layout_box(height),
        "config": _dark_terminal_vega_config(),
        "layer": [
            {
                "mark": {"type": "line", "strokeWidth": 2.3, "point": {"size": 20}},
                "encoding": {
                    "x": {
                        "field": "date",
                        "type": "temporal",
                        "title": "ECB Observation Date",
                        "axis": {"format": "%b %d", "labelAngle": -20},
                    },
                    "y": {
                        "field": "indexed_rate",
                        "type": "quantitative",
                        "title": "Indexed Level (Start = 100)",
                        "axis": {"format": ".1f", "tickCount": 6, "labelLimit": 120},
                        "scale": {"domain": y_domain, "nice": False},
                    },
                    "color": {
                        "field": "pair",
                        "type": "nominal",
                        "title": "Currency Pair",
                        "scale": {
                            "range": ["#38BDF8", "#10B981", "#F59E0B", "#A78BFA", "#F43F5E"]
                        },
                    },
                    "tooltip": [
                        {"field": "pair", "type": "nominal", "title": "Pair"},
                        {"field": "date", "type": "temporal", "title": "Date", "format": "%Y-%m-%d"},
                        {"field": "raw_rate", "type": "quantitative", "title": "ECB Rate", "format": ".6f"},
                        {"field": "indexed_rate", "type": "quantitative", "title": "Index (Base 100)", "format": ".2f"},
                        {"field": "pct_change", "type": "quantitative", "title": "Period Change (%)", "format": "+.2f"},
                    ],
                },
            },
            {
                "mark": {"type": "rule", "color": "#475569", "strokeDash": [4, 4], "strokeWidth": 1.2},
                "encoding": {
                    "y": {
                        "datum": 100,
                        "scale": {"domain": y_domain, "nice": False},
                    }
                },
            },
        ],
    }


def build_watchlist_table_rows(items: tuple[WatchlistItem, ...]) -> list[dict[str, Any]]:
    """Format multi-pair watchlist entries into a compact financial table."""
    rows: list[dict[str, Any]] = []
    for item in items:
        if item.error_message is not None or item.latest_rate is None:
            rows.append(
                {
                    "Currency Pair": item.pair,
                    "Latest Rate": None,
                    "Previous Rate": None,
                    "Absolute Change": None,
                    "Percentage Change (%)": None,
                    "Observation Date": f"Unavailable ({item.error_message})",
                }
            )
            continue

        rows.append(
            {
                "Currency Pair": item.pair,
                "Latest Rate": round(item.latest_rate, 6),
                "Previous Rate": round(item.previous_rate, 6) if item.previous_rate is not None else None,
                "Absolute Change": round(item.absolute_change, 6) if item.absolute_change is not None else None,
                "Percentage Change (%)": round(item.pct_change, 4) if item.pct_change is not None else None,
                "Observation Date": item.observation_date.isoformat() if item.observation_date else "N/A",
            }
        )
    return rows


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
    """Return a dark horizontal bar chart spec comparing candidate model walk-forward MAE."""
    return {
        "title": f"{pair_label} — Walk-Forward MAE Benchmark (Lower Is Better)",
        **_chart_layout_box(220),
        "config": _dark_terminal_vega_config(),
        "mark": {"type": "bar", "cornerRadiusEnd": 4},
        "encoding": {
            "y": {
                "field": "Model",
                "type": "nominal",
                "sort": "x",
                "title": None,
                "axis": {"labelLimit": 240, "labelPadding": 8},
            },
            "x": {
                "field": "Walk-Forward MAE",
                "type": "quantitative",
                "title": "Walk-Forward Mean Absolute Error (MAE)",
                "axis": {"format": ".5f", "tickCount": 5},
            },
            "color": {
                "condition": {
                    "test": "datum.Model === 'PersistenceForecaster'",
                    "value": "#10B981",
                },
                "value": "#475569",
            },
            "tooltip": [
                {"field": "Model", "type": "nominal"},
                {"field": "Walk-Forward MAE", "type": "quantitative", "format": ".6f"},
                {"field": "Walk-Forward RMSE", "type": "quantitative", "format": ".6f"},
                {"field": "Folds", "type": "quantitative"},
            ],
        },
    }
