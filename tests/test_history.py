"""Unit tests for the HistoricalRateService data layer."""

from __future__ import annotations

from datetime import date
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import requests

from src.api.frankfurter import (
    FrankfurterAPIError,
    FrankfurterClient,
    FrankfurterConnectionError,
    InvalidDateRangeError,
    UnsupportedCurrencyError,
)
from src.core.history import (
    EmptyHistoricalDataError,
    HistoricalDataError,
    HistoricalObservation,
    HistoricalRateSeries,
    HistoricalRateService,
)

# ---------------------------------------------------------------------------
# Test Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_client() -> MagicMock:
    """Fixture providing a mock FrankfurterClient to guarantee offline tests."""
    return MagicMock(spec=FrankfurterClient)


@pytest.fixture
def service(mock_client: MagicMock) -> HistoricalRateService:
    """Fixture providing a HistoricalRateService instance backed by mock client."""
    return HistoricalRateService(client=mock_client)


# ---------------------------------------------------------------------------
# 1. Successful Historical Retrieval
# ---------------------------------------------------------------------------


def test_successful_historical_retrieval(
    service: HistoricalRateService, mock_client: MagicMock
) -> None:
    """Verify retrieval of structured historical observations."""
    mock_client.get_historical_rates.return_value = {
        "2026-03-01": 86.20,
        "2026-03-02": 86.35,
        "2026-03-03": 86.50,
    }

    series = service.get_historical_series("USD", "INR", "2026-03-01", "2026-03-03")

    assert isinstance(series, HistoricalRateSeries)
    assert series.source_currency == "USD"
    assert series.target_currency == "INR"
    assert series.start_date == date(2026, 3, 1)
    assert series.end_date == date(2026, 3, 3)
    assert len(series) == 3

    assert series.dates == (date(2026, 3, 1), date(2026, 3, 2), date(2026, 3, 3))
    assert series.rates == (86.20, 86.35, 86.50)

    obs0 = series.observations[0]
    assert isinstance(obs0, HistoricalObservation)
    assert obs0.date == date(2026, 3, 1)
    assert obs0.rate == 86.20

    mock_client.get_historical_rates.assert_called_once_with(
        "USD", "INR", date(2026, 3, 1), date(2026, 3, 3)
    )


# ---------------------------------------------------------------------------
# 2. Chronological Sorting & Monotonicity
# ---------------------------------------------------------------------------


def test_chronological_sorting(
    service: HistoricalRateService, mock_client: MagicMock
) -> None:
    """Verify observations are ordered chronologically even if raw API dict is unordered."""
    mock_client.get_historical_rates.return_value = {
        "2026-03-05": 86.80,
        "2026-03-01": 86.20,
        "2026-03-03": 86.50,
    }

    series = service.get_historical_series("USD", "INR", "2026-03-01", "2026-03-05")

    expected_dates = (date(2026, 3, 1), date(2026, 3, 3), date(2026, 3, 5))
    expected_rates = (86.20, 86.50, 86.80)

    assert series.dates == expected_dates
    assert series.rates == expected_rates


# ---------------------------------------------------------------------------
# 3. Currency-Code Normalization
# ---------------------------------------------------------------------------


def test_currency_code_normalization(
    service: HistoricalRateService, mock_client: MagicMock
) -> None:
    """Verify lowercase and padded currency codes are normalized to uppercase ISO format."""
    mock_client.get_historical_rates.return_value = {"2026-03-01": 86.20}

    series = service.get_historical_series("  usd  ", "inr  ", "2026-03-01", "2026-03-02")

    assert series.source_currency == "USD"
    assert series.target_currency == "INR"
    mock_client.get_historical_rates.assert_called_once_with(
        "USD", "INR", date(2026, 3, 1), date(2026, 3, 2)
    )


# ---------------------------------------------------------------------------
# 4. Empty Historical Result Handling
# ---------------------------------------------------------------------------


def test_empty_historical_result_raises_error(
    service: HistoricalRateService, mock_client: MagicMock
) -> None:
    """Verify that empty observation dictionaries raise EmptyHistoricalDataError."""
    mock_client.get_historical_rates.return_value = {}

    with pytest.raises(EmptyHistoricalDataError, match="No historical exchange rate observations found"):
        service.get_historical_series("USD", "INR", "2026-03-01", "2026-03-02")


# ---------------------------------------------------------------------------
# 5. Invalid Date Range & Interval Bounding
# ---------------------------------------------------------------------------


def test_invalid_date_range_propagation(
    service: HistoricalRateService, mock_client: MagicMock
) -> None:
    """Verify InvalidDateRangeError from client propagates cleanly."""
    mock_client.get_historical_rates.side_effect = InvalidDateRangeError("Start date cannot be after end date.")

    with pytest.raises(InvalidDateRangeError, match="cannot be after end date"):
        service.get_historical_series("USD", "EUR", "2026-03-10", "2026-03-05")


def test_malformed_date_string_format(service: HistoricalRateService) -> None:
    """Verify invalid date strings raise ValueError."""
    with pytest.raises(ValueError, match="Expected format is 'YYYY-MM-DD'"):
        service.get_historical_series("USD", "EUR", "10-03-2026", "2026-03-12")

    with pytest.raises(ValueError, match="must be a YYYY-MM-DD string"):
        service.get_historical_series("USD", "EUR", "", "2026-03-12")


def test_observations_outside_interval_rejected(
    service: HistoricalRateService, mock_client: MagicMock
) -> None:
    """Verify that observations outside [start_date..end_date] are rejected by the service."""
    mock_client.get_historical_rates.return_value = {
        "2026-02-28": 86.20,  # Prior to requested start_date (2026-03-01)
        "2026-03-01": 86.25,
    }
    with pytest.raises(HistoricalDataError, match="falls outside requested interval"):
        service.get_historical_series("USD", "INR", "2026-03-01", "2026-03-05")


# ---------------------------------------------------------------------------
# 6. API Exception Propagation
# ---------------------------------------------------------------------------


def test_api_connection_error_propagation(
    service: HistoricalRateService, mock_client: MagicMock
) -> None:
    """Verify network connection errors propagate without being swallowed."""
    mock_client.get_historical_rates.side_effect = FrankfurterConnectionError("Connection timed out.")

    with pytest.raises(FrankfurterConnectionError, match="Connection timed out"):
        service.get_historical_series("USD", "EUR", "2026-03-01", "2026-03-05")


def test_api_http_error_propagation(
    service: HistoricalRateService, mock_client: MagicMock
) -> None:
    """Verify remote HTTP errors propagate with their status code intact."""
    mock_client.get_historical_rates.side_effect = FrankfurterAPIError("Internal Server Error", 500)

    with pytest.raises(FrankfurterAPIError) as exc_info:
        service.get_historical_series("USD", "EUR", "2026-03-01", "2026-03-05")
    assert exc_info.value.status_code == 500


def test_unsupported_currency_propagation(
    service: HistoricalRateService, mock_client: MagicMock
) -> None:
    """Verify UnsupportedCurrencyError propagates cleanly."""
    mock_client.get_historical_rates.side_effect = UnsupportedCurrencyError("Unsupported currency XYZ.")

    with pytest.raises(UnsupportedCurrencyError, match="Unsupported currency"):
        service.get_historical_series("USD", "XYZ", "2026-03-01", "2026-03-05")


# ---------------------------------------------------------------------------
# 7. Duplicate Observation Dates Validation
# ---------------------------------------------------------------------------


def test_duplicate_dates_rejected(service: HistoricalRateService) -> None:
    """Verify that duplicate observation dates raise HistoricalDataError.

    Architectural Context:
    Under standard Python dictionary and JSON decoding semantics, identical string keys in raw
    JSON are resolved at the decoder level (last-write-wins). This test verifies that if multiple
    parsed observations map to the same calendar date, HistoricalRateService strictly enforces
    monotonic uniqueness and rejects duplicates.
    """
    with patch.object(service._client, "get_historical_rates") as mock_get:
        mock_get.return_value = {"2026-03-01": 86.20, "2026-03-01_dup": 86.25}
        with patch.object(service, "_parse_date") as mock_parse:
            # First two calls parse start_date and end_date, next two parse observation dates
            mock_parse.side_effect = [
                date(2026, 3, 1),
                date(2026, 3, 5),
                date(2026, 3, 1),
                date(2026, 3, 1),  # duplicate date collision
            ]

            with pytest.raises(HistoricalDataError, match="Duplicate observation date encountered"):
                service.get_historical_series("USD", "INR", "2026-03-01", "2026-03-05")


# ---------------------------------------------------------------------------
# 8. Invalid Rate Values Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "invalid_rate",
    [0.0, -1.5, float("inf"), float("-inf"), float("nan"), True, False, "86.5", None],
)
def test_invalid_rate_values_rejected(
    service: HistoricalRateService, mock_client: MagicMock, invalid_rate: Any
) -> None:
    """Verify non-positive, non-finite, boolean, or non-numeric rates raise HistoricalDataError."""
    mock_client.get_historical_rates.return_value = {
        "2026-03-01": 86.20,
        "2026-03-02": invalid_rate,
    }

    with pytest.raises(HistoricalDataError, match="must be"):
        service.get_historical_series("USD", "INR", "2026-03-01", "2026-03-05")


# ---------------------------------------------------------------------------
# 9. Missing Calendar Dates Are Not Fabricated (No Weekends / Holidays)
# ---------------------------------------------------------------------------


def test_missing_dates_are_not_fabricated(
    service: HistoricalRateService, mock_client: MagicMock
) -> None:
    """Verify that weekend gaps are preserved and no synthetic dates are created."""
    # Friday to Monday range (ECB closed Saturday and Sunday)
    mock_client.get_historical_rates.return_value = {
        "2026-03-06": 86.20,  # Friday
        "2026-03-09": 86.40,  # Monday
    }

    series = service.get_historical_series("USD", "INR", "2026-03-06", "2026-03-09")

    assert len(series) == 2
    assert series.dates == (date(2026, 3, 6), date(2026, 3, 9))
    assert date(2026, 3, 7) not in series.dates  # Saturday
    assert date(2026, 3, 8) not in series.dates  # Sunday


# ---------------------------------------------------------------------------
# 10. Dependency Injection
# ---------------------------------------------------------------------------


def test_dependency_injection_custom_client(mock_client: MagicMock) -> None:
    """Verify custom injected FrankfurterClient is preserved."""
    svc = HistoricalRateService(client=mock_client)
    assert svc.client is mock_client


@patch("src.core.history.get_default_client")
def test_dependency_injection_default_client(mock_get_default: MagicMock) -> None:
    """Verify default client is retrieved when client is None."""
    mock_default = MagicMock(spec=FrankfurterClient)
    mock_get_default.return_value = mock_default

    svc = HistoricalRateService()
    assert svc.client is mock_default
    mock_get_default.assert_called_once()


# ---------------------------------------------------------------------------
# 11. Client + Service Boundary Integration (Offline Mocked HTTP Session)
# ---------------------------------------------------------------------------


def _make_session_response(payload: dict[str, Any]) -> MagicMock:
    resp = MagicMock(spec=requests.Response)
    resp.status_code = 200
    resp.text = str(payload)
    resp.json.return_value = payload
    return resp


def test_integration_weekend_start_filters_preceding_observation_preserving_range() -> None:
    """Verify client filters preceding dates while service preserves requested range and ordering."""
    mock_session = MagicMock(spec=requests.Session)
    mock_session.request.return_value = _make_session_response({
        "amount": 1.0,
        "base": "EUR",
        "start_date": "2022-12-30",
        "end_date": "2023-01-03",
        "rates": {
            "2023-01-03": {"USD": 1.0545},
            "2022-12-30": {"USD": 1.0666},  # Preceding observation (< 2023-01-01)
            "2023-01-02": {"USD": 1.0683},
        },
    })
    svc = HistoricalRateService(client=FrankfurterClient(session=mock_session))

    series = svc.get_historical_series("EUR", "USD", "2023-01-01", "2023-01-04")

    assert series.start_date == date(2023, 1, 1)  # Requested range unchanged
    assert series.end_date == date(2023, 1, 4)
    assert series.dates == (date(2023, 1, 2), date(2023, 1, 3))
    assert series.rates == (1.0683, 1.0545)


def test_integration_all_observations_excluded_raises_empty_historical_data_error() -> None:
    """Verify EmptyHistoricalDataError is raised when all API dates precede start_date."""
    mock_session = MagicMock(spec=requests.Session)
    mock_session.request.return_value = _make_session_response({
        "amount": 1.0,
        "base": "EUR",
        "start_date": "2022-12-30",
        "end_date": "2022-12-30",
        "rates": {"2022-12-30": {"USD": 1.0666}},
    })
    svc = HistoricalRateService(client=FrankfurterClient(session=mock_session))

    with pytest.raises(EmptyHistoricalDataError, match="No historical exchange rate observations found"):
        svc.get_historical_series("EUR", "USD", "2023-01-01", "2023-01-01")
