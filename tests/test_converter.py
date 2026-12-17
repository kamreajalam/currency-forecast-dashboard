"""Unit tests for the CurrencyConverter core domain logic."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from src.api.frankfurter import (
    FrankfurterAPIError,
    FrankfurterClient,
    FrankfurterConnectionError,
    FrankfurterResponseError,
    InvalidCurrencyError,
    UnsupportedCurrencyError,
)
from src.core.converter import ConversionResult, CurrencyConverter

# ---------------------------------------------------------------------------
# Test Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_client() -> MagicMock:
    """Fixture providing a mock FrankfurterClient to guarantee offline testing."""
    return MagicMock(spec=FrankfurterClient)


@pytest.fixture
def converter(mock_client: MagicMock) -> CurrencyConverter:
    """Fixture providing a CurrencyConverter instance backed by a mock client."""
    return CurrencyConverter(client=mock_client)


# ---------------------------------------------------------------------------
# Conversion Calculations & Structured Result Tests
# ---------------------------------------------------------------------------


def test_normal_conversion(converter: CurrencyConverter, mock_client: MagicMock) -> None:
    """Verify standard conversion computes accurate amount and returns structured result."""
    mock_client.get_latest_rate.return_value = 86.45

    result = converter.convert(100.0, "USD", "INR")

    assert isinstance(result, ConversionResult)
    assert result.original_amount == 100.0
    assert result.source_currency == "USD"
    assert result.target_currency == "INR"
    assert result.exchange_rate == 86.45
    assert result.converted_amount == 8645.0
    mock_client.get_latest_rate.assert_called_once_with("USD", "INR")


def test_same_currency_conversion(converter: CurrencyConverter, mock_client: MagicMock) -> None:
    """Verify same-currency conversion yields 1.0 exchange rate and exact original amount."""
    mock_client.get_latest_rate.return_value = 1.0

    result = converter.convert(250.75, "EUR", "EUR")

    assert result.original_amount == 250.75
    assert result.source_currency == "EUR"
    assert result.target_currency == "EUR"
    assert result.exchange_rate == 1.0
    assert result.converted_amount == 250.75
    mock_client.get_latest_rate.assert_called_once_with("EUR", "EUR")


def test_zero_amount_conversion(converter: CurrencyConverter, mock_client: MagicMock) -> None:
    """Verify converting an amount of 0.0 results in 0.0 converted amount."""
    mock_client.get_latest_rate.return_value = 0.85

    result = converter.convert(0, "USD", "GBP")

    assert result.original_amount == 0.0
    assert result.converted_amount == 0.0
    assert result.exchange_rate == 0.85


def test_decimal_precision_no_premature_rounding(
    converter: CurrencyConverter, mock_client: MagicMock
) -> None:
    """Verify calculations preserve floating-point precision without premature rounding."""
    mock_client.get_latest_rate.return_value = 1.08234567

    result = converter.convert(12.3456, "EUR", "USD")

    expected = 12.3456 * 1.08234567
    assert result.original_amount == 12.3456
    assert result.exchange_rate == 1.08234567
    assert result.converted_amount == expected
    # Ensure internal calculation was not forcibly truncated to 2 decimal places
    assert result.converted_amount != round(expected, 2)


# ---------------------------------------------------------------------------
# Amount Validation Edge Cases
# ---------------------------------------------------------------------------


def test_negative_amount_rejected(converter: CurrencyConverter) -> None:
    """Verify negative amounts raise ValueError."""
    with pytest.raises(ValueError, match="cannot be negative"):
        converter.convert(-0.01, "USD", "EUR")

    with pytest.raises(ValueError, match="cannot be negative"):
        converter.convert(-100, "USD", "EUR")


@pytest.mark.parametrize("invalid_special_float", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_amount_rejected(
    converter: CurrencyConverter, invalid_special_float: float
) -> None:
    """Verify NaN and infinities raise ValueError."""
    with pytest.raises(ValueError, match="must be a finite number"):
        converter.convert(invalid_special_float, "USD", "EUR")


@pytest.mark.parametrize("boolean_value", [True, False])
def test_boolean_amount_rejected(converter: CurrencyConverter, boolean_value: bool) -> None:
    """Verify booleans are explicitly rejected even though bool subclasses int in Python."""
    with pytest.raises(ValueError, match="must be a numeric value"):
        converter.convert(boolean_value, "USD", "EUR")


@pytest.mark.parametrize("non_numeric", ["100", None, [], {}, (1, 2)])
def test_non_numeric_amount_rejected(converter: CurrencyConverter, non_numeric: Any) -> None:
    """Verify non-numeric types raise ValueError."""
    with pytest.raises(ValueError, match="must be a numeric value"):
        converter.convert(non_numeric, "USD", "EUR")


# ---------------------------------------------------------------------------
# Currency Code & API Exception Propagation
# ---------------------------------------------------------------------------


def test_invalid_currency_code_propagation(
    converter: CurrencyConverter, mock_client: MagicMock
) -> None:
    """Verify InvalidCurrencyError from client propagates cleanly."""
    mock_client.get_latest_rate.side_effect = InvalidCurrencyError("Invalid currency code 'US'.")

    with pytest.raises(InvalidCurrencyError, match="Invalid currency code"):
        converter.convert(100.0, "US", "EUR")


def test_unsupported_currency_propagation(
    converter: CurrencyConverter, mock_client: MagicMock
) -> None:
    """Verify UnsupportedCurrencyError from client propagates cleanly."""
    mock_client.get_latest_rate.side_effect = UnsupportedCurrencyError("Unsupported currency 'XYZ'.")

    with pytest.raises(UnsupportedCurrencyError, match="Unsupported currency"):
        converter.convert(100.0, "USD", "XYZ")


def test_api_network_exception_propagation(
    converter: CurrencyConverter, mock_client: MagicMock
) -> None:
    """Verify FrankfurterConnectionError propagates cleanly."""
    mock_client.get_latest_rate.side_effect = FrankfurterConnectionError("Connection timed out.")

    with pytest.raises(FrankfurterConnectionError, match="Connection timed out"):
        converter.convert(100.0, "USD", "EUR")


def test_api_http_error_propagation(
    converter: CurrencyConverter, mock_client: MagicMock
) -> None:
    """Verify FrankfurterAPIError propagates cleanly."""
    mock_client.get_latest_rate.side_effect = FrankfurterAPIError("Internal Server Error", 500)

    with pytest.raises(FrankfurterAPIError) as exc_info:
        converter.convert(100.0, "USD", "EUR")
    assert exc_info.value.status_code == 500


def test_api_response_error_propagation(
    converter: CurrencyConverter, mock_client: MagicMock
) -> None:
    """Verify FrankfurterResponseError propagates cleanly."""
    mock_client.get_latest_rate.side_effect = FrankfurterResponseError("Malformed rates payload.")

    with pytest.raises(FrankfurterResponseError, match="Malformed rates payload"):
        converter.convert(100.0, "USD", "EUR")


# ---------------------------------------------------------------------------
# Dependency Injection & Default Initialization Tests
# ---------------------------------------------------------------------------


def test_dependency_injection_custom_client(mock_client: MagicMock) -> None:
    """Verify CurrencyConverter stores and exposes the injected client."""
    conv = CurrencyConverter(client=mock_client)
    assert conv.client is mock_client


@patch("src.core.converter.get_default_client")
def test_default_client_initialization(mock_get_default: MagicMock) -> None:
    """Verify CurrencyConverter defaults to get_default_client() when client is None."""
    mock_default_instance = MagicMock(spec=FrankfurterClient)
    mock_get_default.return_value = mock_default_instance

    conv = CurrencyConverter()
    assert conv.client is mock_default_instance
    mock_get_default.assert_called_once()
