"""Centralized domain configuration for Currency Intelligence Agent."""

from __future__ import annotations

# Default base and target currencies for conversion and dashboard initialization
DEFAULT_BASE_CURRENCY: str = "USD"
DEFAULT_TARGET_CURRENCY: str = "EUR"

# Curated priority currencies frequently traded in major Forex markets.
# Note: Full authoritative currency catalog is dynamically fetched from the API provider.
POPULAR_CURRENCIES: tuple[str, ...] = (
    "USD",
    "EUR",
    "GBP",
    "INR",
    "JPY",
    "CAD",
    "AUD",
    "CHF",
    "CNY",
    "AED",
    "KWD",
)
