"""Visual styling, semantic HTML helpers, and numeric formatters for Currency Intelligence."""

from __future__ import annotations

import html
from typing import Literal


def get_terminal_css() -> str:
    """Return scoped dark financial terminal CSS for Streamlit components."""
    return """
<style>
    .block-container {
        padding-top: 1.15rem;
        padding-bottom: 1.8rem;
        max-width: 1440px;
    }

    hr {
        margin: 0.9rem 0;
        border-color: #1E293B;
    }

    .ci-topbar {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 0.75rem;
        padding: 0.85rem 1.15rem;
        margin-bottom: 0.65rem;
        background-color: #111827;
        border: 1px solid #1E293B;
        border-radius: 8px;
    }

    .ci-brand-title {
        font-size: 1.25rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        color: #F8FAFC;
        margin: 0;
        line-height: 1.2;
    }

    .ci-brand-tagline {
        font-size: 0.84rem;
        color: #94A3B8;
        margin: 0.2rem 0 0 0;
    }

    .ci-source-pill {
        display: inline-block;
        padding: 0.32rem 0.72rem;
        font-size: 0.76rem;
        font-weight: 600;
        color: #CBD5E1;
        background-color: #0B1220;
        border: 1px solid #334155;
        border-radius: 999px;
        letter-spacing: 0.02em;
    }

    /* Style top horizontal radio menu into clean terminal navigation tabs */
    div[data-testid="stRadio"] > div[role="radiogroup"] {
        gap: 0.45rem;
        background-color: #0F172A;
        padding: 0.35rem;
        border: 1px solid #1E293B;
        border-radius: 8px;
        margin-bottom: 0.75rem;
    }

    div[data-testid="stRadio"] > div[role="radiogroup"] > label {
        background-color: transparent;
        border: 1px solid transparent;
        border-radius: 6px;
        padding: 0.35rem 0.9rem;
        margin: 0;
    }

    div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) {
        background-color: #1E293B;
        border-color: #38BDF8;
    }

    .ci-panel {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 0.95rem 1.05rem;
        margin-bottom: 0.65rem;
    }

    .ci-panel-title {
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.07em;
        text-transform: uppercase;
        color: #94A3B8;
        margin-bottom: 0.6rem;
        border-bottom: 1px solid #1E293B;
        padding-bottom: 0.42rem;
    }

    .ci-kv-row {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        gap: 0.65rem;
        padding: 0.4rem 0;
        border-bottom: 1px solid rgba(30, 41, 59, 0.7);
        font-size: 0.87rem;
    }

    .ci-kv-row:last-child {
        border-bottom: none;
    }

    .ci-kv-label {
        color: #94A3B8;
        font-weight: 500;
    }

    .ci-kv-value {
        color: #F8FAFC;
        font-weight: 600;
        font-variant-numeric: tabular-nums;
        text-align: right;
    }

    .ci-pos {
        color: #10B981;
    }

    .ci-neg {
        color: #EF4444;
    }

    .ci-amber {
        color: #F59E0B;
    }

    .ci-badge {
        display: inline-block;
        padding: 0.16rem 0.5rem;
        font-size: 0.72rem;
        font-weight: 600;
        border-radius: 4px;
        letter-spacing: 0.03em;
    }

    .ci-badge-observed {
        background-color: rgba(56, 189, 248, 0.14);
        color: #38BDF8;
        border: 1px solid rgba(56, 189, 248, 0.35);
    }

    .ci-badge-forecast {
        background-color: rgba(245, 158, 11, 0.14);
        color: #F59E0B;
        border: 1px solid rgba(245, 158, 11, 0.35);
    }

    .ci-badge-positive {
        background-color: rgba(16, 185, 129, 0.14);
        color: #10B981;
        border: 1px solid rgba(16, 185, 129, 0.35);
    }

    .ci-badge-negative {
        background-color: rgba(239, 68, 68, 0.14);
        color: #EF4444;
        border: 1px solid rgba(239, 68, 68, 0.35);
    }

    .ci-subnote {
        font-size: 0.78rem;
        color: #94A3B8;
        line-height: 1.45;
        margin-top: 0.5rem;
    }

    /* Uniform KPI cards that prevent clipping of long model names */
    [data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 0.75rem 0.9rem;
        min-height: 108px;
        height: 100%;
    }

    [data-testid="stMetricLabel"] p {
        font-size: 0.80rem;
        color: #94A3B8;
        white-space: normal;
        line-height: 1.25;
    }

    [data-testid="stMetricValue"] > div {
        font-size: clamp(1.05rem, 1.32vw, 1.42rem);
        line-height: 1.25;
        white-space: normal;
        overflow-wrap: anywhere;
        text-overflow: unset;
        font-variant-numeric: tabular-nums;
    }

    [data-testid="stMetricDelta"] > div {
        font-size: 0.78rem;
        white-space: normal;
        overflow-wrap: anywhere;
    }
</style>
"""


def format_rate(rate: float) -> str:
    """Format an exchange rate cleanly according to numeric scale."""
    return f"{rate:,.4f}" if rate >= 1.0 else f"{rate:,.6f}"


def format_signed_rate(value: float) -> str:
    """Format a signed rate change consistently."""
    return f"{value:+,.4f}" if abs(value) >= 1.0 else f"{value:+,.6f}"


def format_pair_convention(source: str, target: str) -> str:
    """Describe Base/Quote orientation clearly to avoid reciprocal confusion."""
    return f"1 {source.strip().upper()} quoted in {target.strip().upper()}"


def render_badge_html(
    label: str,
    tone: Literal["observed", "forecast", "positive", "negative"] = "observed",
) -> str:
    """Return an escaped HTML semantic status badge."""
    safe_label = html.escape(label)
    return f"<span class='ci-badge ci-badge-{tone}'>{safe_label}</span>"
