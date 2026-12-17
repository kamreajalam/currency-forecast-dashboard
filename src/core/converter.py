"""Currency Converter Module.

Provides a clean, framework-agnostic currency conversion engine decoupled
from any UI or transport layer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from src.api.frankfurter import (
    FrankfurterClient,
    get_default_client,
)


@dataclass(frozen=True)
class ConversionResult:
    """Immutable structured result representing a completed currency conversion."""

    original_amount: float
    source_currency: str
    target_currency: str
    exchange_rate: float
    converted_amount: float


class CurrencyConverter:
    """Core domain service for executing foreign exchange currency conversions."""

    def __init__(self, client: FrankfurterClient | None = None) -> None:
        """Initialize CurrencyConverter with dependency injection.

        Args:
            client: Optional FrankfurterClient instance. If None, the default client is used.
        """
        self._client = client if client is not None else get_default_client()

    @property
    def client(self) -> FrankfurterClient:
        """Return the underlying FrankfurterClient instance."""
        return self._client

    def convert(
        self,
        amount: float,
        source_currency: str,
        target_currency: str,
    ) -> ConversionResult:
        """Convert a monetary amount from a source currency to a target currency.

        Args:
            amount: Non-negative finite numeric amount to convert.
            source_currency: Three-letter ISO source currency code.
            target_currency: Three-letter ISO target currency code.

        Returns:
            ConversionResult containing conversion details and exact unrounded converted amount.

        Raises:
            ValueError: If amount is negative, infinite, NaN, non-numeric, or a boolean.
            InvalidCurrencyError: If currency codes are malformed.
            UnsupportedCurrencyError: If a currency is not supported by the provider.
            FrankfurterConnectionError: If network connectivity fails.
            FrankfurterAPIError: If the remote API returns an HTTP error.
            FrankfurterResponseError: If the API returns invalid or missing rate data.
        """
        validated_amount = self._validate_amount(amount)

        # Retrieve exchange rate via the client (handles same-currency and validation)
        rate = self._client.get_latest_rate(source_currency, target_currency)

        # Normalize currency codes as uppercase strings matching client behavior
        norm_source = str(source_currency).strip().upper()
        norm_target = str(target_currency).strip().upper()

        # Calculate exact converted amount without premature rounding
        converted_amount = validated_amount * rate

        return ConversionResult(
            original_amount=validated_amount,
            source_currency=norm_source,
            target_currency=norm_target,
            exchange_rate=rate,
            converted_amount=converted_amount,
        )

    @staticmethod
    def _validate_amount(amount: Any) -> float:
        """Validate that an amount is a numeric, finite, non-negative value and not a boolean."""
        if isinstance(amount, bool) or not isinstance(amount, (int, float)):
            raise ValueError(  # noqa: TRY004
                f"Conversion amount must be a numeric value, got {type(amount).__name__}."
            )

        val = float(amount)
        if not math.isfinite(val):
            raise ValueError(f"Conversion amount must be a finite number, got {amount}.")

        if val < 0.0:
            raise ValueError(f"Conversion amount cannot be negative, got {amount}.")

        return val
