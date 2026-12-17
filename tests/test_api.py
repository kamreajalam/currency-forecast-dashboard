"""Unit tests for the Frankfurter API client module."""

from __future__ import annotations

import io
from datetime import datetime, timedelta, timezone
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import requests
from requests.adapters import HTTPAdapter
from urllib3.connectionpool import HTTPConnectionPool
from urllib3.response import HTTPResponse

from src.api.frankfurter import (
    FrankfurterAPIError,
    FrankfurterClient,
    FrankfurterConnectionError,
    FrankfurterError,
    FrankfurterResponseError,
    InvalidCurrencyError,
    InvalidDateRangeError,
    UnsupportedCurrencyError,
    get_historical_rates,
    get_latest_rate,
    get_latest_rates,
    get_supported_currencies,
)

# ---------------------------------------------------------------------------
# Test Fixtures & Helpers
# ---------------------------------------------------------------------------


def make_mock_response(
    status_code: int = 200,
    json_data: Any = None,
    text: str = "",
) -> MagicMock:
    """Helper to generate a mock requests.Response object for unit tests."""
    mock_resp = MagicMock(spec=requests.Response)
    mock_resp.status_code = status_code
    mock_resp.text = text or (str(json_data) if json_data is not None else "")
    if json_data is not None:
        mock_resp.json.return_value = json_data
    else:
        mock_resp.json.side_effect = ValueError("No JSON available")
    return mock_resp


def make_urllib3_response(status_code: int, body_bytes: bytes = b"") -> HTTPResponse:
    """Helper to construct an HTTPResponse object for urllib3 connection pool tests."""
    return HTTPResponse(
        body=io.BytesIO(body_bytes),
        status=status_code,
        preload_content=False,
    )


@pytest.fixture
def client() -> FrankfurterClient:
    """Returns a client instance with a mocked session to guarantee zero network calls."""
    mock_session = MagicMock(spec=requests.Session)
    return FrankfurterClient(session=mock_session)


# ---------------------------------------------------------------------------
# Client Configuration Validation Tests (Constructor Arguments)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "invalid_timeout",
    [-5.0, 0, 0.0, float("inf"), float("-inf"), float("nan"), "10", True, None],
)
def test_constructor_invalid_timeout(invalid_timeout: Any) -> None:
    """Verify timeout must be a strictly positive finite number."""
    with pytest.raises(ValueError, match="timeout must be"):
        FrankfurterClient(timeout=invalid_timeout)


@pytest.mark.parametrize(
    "invalid_retries",
    [-1, -10, 1.5, "3", True, False, None],
)
def test_constructor_invalid_max_retries(invalid_retries: Any) -> None:
    """Verify max_retries must be a non-negative integer."""
    with pytest.raises(ValueError, match="max_retries must be"):
        FrankfurterClient(max_retries=invalid_retries)


@pytest.mark.parametrize(
    "invalid_backoff",
    [-0.5, -2, float("inf"), float("nan"), "0.5", True, None],
)
def test_constructor_invalid_backoff_factor(invalid_backoff: Any) -> None:
    """Verify backoff_factor must be a non-negative finite number."""
    with pytest.raises(ValueError, match="backoff_factor must be"):
        FrankfurterClient(backoff_factor=invalid_backoff)


@pytest.mark.parametrize(
    "invalid_url",
    ["", "   ", "ftp://api.frankfurter.dev", "api.frankfurter.dev", 123, None],
)
def test_constructor_invalid_base_url(invalid_url: Any) -> None:
    """Verify base_url must be a non-empty string starting with http:// or https://."""
    with pytest.raises(ValueError, match="base_url must"):
        FrankfurterClient(base_url=invalid_url)


def test_constructor_valid_boundary_values() -> None:
    """Verify valid edge values (retries=0, backoff=0, small timeout) are accepted."""
    c = FrankfurterClient(timeout=0.001, max_retries=0, backoff_factor=0.0)
    assert c.timeout == 0.001
    assert c.max_retries == 0
    assert c.backoff_factor == 0.0
    c.close()


# ---------------------------------------------------------------------------
# Custom Session Behavior & Dependency Injection Tests
# ---------------------------------------------------------------------------


def test_custom_session_preserves_configuration() -> None:
    """Verify custom Session preserves its adapters, headers, and does not alter them."""
    custom_session = requests.Session()
    custom_session.headers["X-Custom-Header"] = "TestValue"

    # Inject custom session
    client = FrankfurterClient(session=custom_session)
    assert client._session is custom_session
    assert client._session.headers.get("X-Custom-Header") == "TestValue"

    # Verify client did NOT override custom session adapters
    # Default requests Session has HTTPAdapter with max_retries=0
    https_adapter = custom_session.adapters.get("https://")
    assert isinstance(https_adapter, HTTPAdapter)
    # The caller session's retry configuration remains untouched
    assert https_adapter.max_retries.total == 0

    client.close()


# ---------------------------------------------------------------------------
# Actual Offline Retry Execution Tests (Verifying Real urllib3 Retries)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("status_code", [429, 500, 502, 503, 504])
def test_actual_retry_execution_on_transient_status_codes(status_code: int) -> None:
    """Verify urllib3 Retry actually retries HTTP 429 and 5xx up to max_retries count."""
    client = FrankfurterClient(max_retries=2, backoff_factor=0.0)

    with patch.object(HTTPConnectionPool, "_make_request") as mock_make:
        mock_make.return_value = make_urllib3_response(status_code, b"Error body")

        with pytest.raises(FrankfurterAPIError) as exc_info:
            client.get_latest_rate("USD", "INR")

        assert exc_info.value.status_code == status_code
        # Initial attempt + 2 retries = 3 calls
        assert mock_make.call_count == 3

    client.close()


@pytest.mark.parametrize("status_code", [400, 404, 422])
def test_permanent_4xx_errors_are_never_retried(status_code: int) -> None:
    """Verify that permanent client errors (400, 404, 422) fail fast with exactly 1 call."""
    client = FrankfurterClient(max_retries=3, backoff_factor=0.0)

    with patch.object(HTTPConnectionPool, "_make_request") as mock_make:
        mock_make.return_value = make_urllib3_response(status_code, b"Permanent error")

        with pytest.raises(FrankfurterError):
            client.get_latest_rate("USD", "INR")

        # Must execute exactly once (no retries)
        assert mock_make.call_count == 1

    client.close()


def test_retry_recovery_on_intermittent_failure() -> None:
    """Verify that if a transient error is followed by a 200 OK, the request succeeds."""
    client = FrankfurterClient(max_retries=2, backoff_factor=0.0)
    success_body = b'{"amount":1.0,"base":"USD","rates":{"INR":86.45}}'

    with patch.object(HTTPConnectionPool, "_make_request") as mock_make:
        # First call: 503 Service Unavailable, Second call: 200 OK
        mock_make.side_effect = [
            make_urllib3_response(503, b"Service Unavailable"),
            make_urllib3_response(200, success_body),
        ]

        rate = client.get_latest_rate("USD", "INR")
        assert rate == 86.45
        assert mock_make.call_count == 2

    client.close()


def test_retry_count_matches_configured_maximum() -> None:
    """Verify that configuring max_retries=1 results in exactly 2 total attempts."""
    client = FrankfurterClient(max_retries=1, backoff_factor=0.0)

    with patch.object(HTTPConnectionPool, "_make_request") as mock_make:
        mock_make.return_value = make_urllib3_response(500, b"Internal Error")

        with pytest.raises(FrankfurterAPIError):
            client.get_latest_rate("USD", "INR")

        assert mock_make.call_count == 2

    client.close()


# ---------------------------------------------------------------------------
# Successful Retrieval Tests
# ---------------------------------------------------------------------------


def test_get_latest_rate_success(client: FrankfurterClient) -> None:
    """Verify successful retrieval of a single currency pair rate."""
    mock_data = {
        "amount": 1.0,
        "base": "USD",
        "date": "2026-03-20",
        "rates": {"INR": 86.45},
    }
    client._session.request.return_value = make_mock_response(200, mock_data)

    rate = client.get_latest_rate("USD", "INR")
    assert rate == 86.45

    client._session.request.assert_called_once_with(
        method="GET",
        url="https://api.frankfurter.dev/v1/latest",
        params={"base": "USD", "symbols": "INR"},
        timeout=client.timeout,
    )


def test_get_latest_rate_identity(client: FrankfurterClient) -> None:
    """Verify that same base and target returns 1.0 without making an HTTP request."""
    rate = client.get_latest_rate("USD", "USD")
    assert rate == 1.0
    client._session.request.assert_not_called()


def test_get_latest_rates_success(client: FrankfurterClient) -> None:
    """Verify successful retrieval of all available rates for a base currency."""
    mock_data = {
        "amount": 1.0,
        "base": "EUR",
        "date": "2026-03-20",
        "rates": {"USD": 1.08, "GBP": 0.85, "JPY": 160.2},
    }
    client._session.request.return_value = make_mock_response(200, mock_data)

    rates = client.get_latest_rates("EUR")
    assert rates == {"USD": 1.08, "GBP": 0.85, "JPY": 160.2}


def test_get_historical_rates_success(client: FrankfurterClient) -> None:
    """Verify retrieval and proper date-sorted structuring of historical series."""
    mock_data = {
        "amount": 1.0,
        "base": "USD",
        "start_date": "2026-03-01",
        "end_date": "2026-03-03",
        "rates": {
            "2026-03-03": {"INR": 86.50},
            "2026-03-01": {"INR": 86.20},
            "2026-03-02": {"INR": 86.35},
        },
    }
    client._session.request.return_value = make_mock_response(200, mock_data)

    series = client.get_historical_rates("USD", "INR", "2026-03-01", "2026-03-03")

    assert list(series.keys()) == ["2026-03-01", "2026-03-02", "2026-03-03"]
    assert series["2026-03-01"] == 86.20
    assert series["2026-03-02"] == 86.35
    assert series["2026-03-03"] == 86.50


def test_get_supported_currencies_success(client: FrankfurterClient) -> None:
    """Verify retrieval of supported currency dictionary."""
    mock_currencies = {
        "EUR": "Euro",
        "USD": "United States Dollar",
        "INR": "Indian Rupee",
    }
    client._session.request.return_value = make_mock_response(200, mock_currencies)

    currencies = client.get_supported_currencies()
    assert currencies == mock_currencies


# ---------------------------------------------------------------------------
# Exchange Rate Value Validation Tests (Finite & Strictly Positive)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "invalid_rate",
    [0.0, -1.5, float("inf"), float("-inf"), float("nan"), "invalid_str", None],
)
def test_rate_value_must_be_strictly_positive_and_finite(
    client: FrankfurterClient, invalid_rate: Any
) -> None:
    """Verify rates that are zero, negative, infinite, NaN, or non-numeric are rejected."""
    mock_data = {
        "amount": 1.0,
        "base": "USD",
        "date": "2026-03-20",
        "rates": {"INR": invalid_rate},
    }
    client._session.request.return_value = make_mock_response(200, mock_data)

    with pytest.raises(FrankfurterResponseError, match="must be finite and strictly positive|Non-numeric"):
        client.get_latest_rate("USD", "INR")


def test_historical_rate_value_must_be_strictly_positive(client: FrankfurterClient) -> None:
    """Verify non-positive rates in historical data trigger FrankfurterResponseError."""
    mock_data = {
        "amount": 1.0,
        "base": "USD",
        "start_date": "2026-03-01",
        "end_date": "2026-03-02",
        "rates": {
            "2026-03-01": {"INR": 86.20},
            "2026-03-02": {"INR": -5.0},
        },
    }
    client._session.request.return_value = make_mock_response(200, mock_data)

    with pytest.raises(FrankfurterResponseError, match="must be finite and strictly positive"):
        client.get_historical_rates("USD", "INR", "2026-03-01", "2026-03-02")


# ---------------------------------------------------------------------------
# Historical Response Date Validation (Key Format & Range Bounding)
# ---------------------------------------------------------------------------


def test_historical_response_malformed_date_key(client: FrankfurterClient) -> None:
    """Verify malformed date key in API rates dictionary raises FrankfurterResponseError."""
    mock_data = {
        "amount": 1.0,
        "base": "USD",
        "rates": {"not-a-valid-date": {"INR": 86.20}},
    }
    client._session.request.return_value = make_mock_response(200, mock_data)

    with pytest.raises(FrankfurterResponseError, match="Invalid date format in historical response key"):
        client.get_historical_rates("USD", "INR", "2026-03-01", "2026-03-05")


def test_historical_response_malformed_date_key_mixed_with_valid(client: FrankfurterClient) -> None:
    """Verify malformed date keys fail even alongside valid or preceding observations."""
    mock_data = {
        "amount": 1.0,
        "base": "USD",
        "rates": {
            "2022-12-30": {"INR": 82.70},
            "bad-date": {"INR": 82.75},
            "2023-01-02": {"INR": 82.78},
        },
    }
    client._session.request.return_value = make_mock_response(200, mock_data)

    with pytest.raises(FrankfurterResponseError, match="Invalid date format in historical response key"):
        client.get_historical_rates("USD", "INR", "2023-01-01", "2023-01-05")


def test_historical_response_excludes_date_before_start_date(client: FrankfurterClient) -> None:
    """Verify preceding observations returned before start_date are excluded cleanly."""
    mock_data = {
        "amount": 1.0,
        "base": "USD",
        "rates": {
            "2026-02-28": {"INR": 85.90},  # Preceding observation (< start_date)
            "2026-03-01": {"INR": 86.20},
        },
    }
    client._session.request.return_value = make_mock_response(200, mock_data)

    series = client.get_historical_rates("USD", "INR", "2026-03-01", "2026-03-05")
    assert series == {"2026-03-01": 86.20}
    assert "2026-02-28" not in series


def test_historical_weekend_start_excludes_preceding_observation(client: FrankfurterClient) -> None:
    """Verify weekend start_date (2023-01-01 Sun) drops 2022-12-30 and keeps active dates."""
    mock_data = {
        "amount": 1.0,
        "base": "EUR",
        "start_date": "2022-12-30",
        "end_date": "2023-01-03",
        "rates": {
            "2022-12-30": {"USD": 1.0666},
            "2023-01-02": {"USD": 1.0683},
            "2023-01-03": {"USD": 1.0545},
        },
    }
    client._session.request.return_value = make_mock_response(200, mock_data)

    series = client.get_historical_rates("EUR", "USD", "2023-01-01", "2023-01-05")
    assert list(series.keys()) == ["2023-01-02", "2023-01-03"]
    assert series["2023-01-02"] == 1.0683
    assert series["2023-01-03"] == 1.0545
    assert "2023-01-01" not in series  # No synthetic weekend date fabricated


def test_historical_holiday_start_excludes_preceding_observation(client: FrankfurterClient) -> None:
    """Verify holiday start_date (Good Friday 2026-04-03) drops 2026-04-02 and keeps active dates."""
    mock_data = {
        "amount": 1.0,
        "base": "EUR",
        "start_date": "2026-04-02",
        "end_date": "2026-04-07",
        "rates": {
            "2026-04-02": {"USD": 1.0810},  # Maundy Thursday (< holiday start_date)
            "2026-04-07": {"USD": 1.0840},  # Tuesday after Easter Monday
        },
    }
    client._session.request.return_value = make_mock_response(200, mock_data)

    series = client.get_historical_rates("EUR", "USD", "2026-04-03", "2026-04-07")
    assert series == {"2026-04-07": 1.0840}


def test_historical_end_date_boundary_inclusive(client: FrankfurterClient) -> None:
    """Verify observation falling exactly on end_date is included."""
    mock_data = {
        "amount": 1.0,
        "base": "USD",
        "rates": {
            "2026-03-04": {"INR": 86.30},
            "2026-03-05": {"INR": 86.45},  # Exactly on end_date
        },
    }
    client._session.request.return_value = make_mock_response(200, mock_data)

    series = client.get_historical_rates("USD", "INR", "2026-03-01", "2026-03-05")
    assert list(series.keys()) == ["2026-03-04", "2026-03-05"]


def test_historical_both_boundaries_in_one_response(client: FrankfurterClient) -> None:
    """Verify handling when preceding date, exact bounds, and post-end dates appear."""
    # Case A: Preceding date + dates on both inclusive start_date and end_date bounds
    mock_valid_bounds = {
        "amount": 1.0,
        "base": "USD",
        "rates": {
            "2026-02-28": {"INR": 85.90},  # Before start_date -> excluded
            "2026-03-01": {"INR": 86.20},  # Exactly on start_date -> kept
            "2026-03-05": {"INR": 86.50},  # Exactly on end_date -> kept
        },
    }
    client._session.request.return_value = make_mock_response(200, mock_valid_bounds)
    series = client.get_historical_rates("USD", "INR", "2026-03-01", "2026-03-05")
    assert series == {"2026-03-01": 86.20, "2026-03-05": 86.50}

    # Case B: Preceding date AND date strictly after end_date in same response -> rejected
    mock_post_end = {
        "amount": 1.0,
        "base": "USD",
        "rates": {
            "2026-02-28": {"INR": 85.90},
            "2026-03-01": {"INR": 86.20},
            "2026-03-06": {"INR": 86.60},  # Strictly after end_date
        },
    }
    client._session.request.return_value = make_mock_response(200, mock_post_end)
    with pytest.raises(FrankfurterResponseError, match="outside the requested range"):
        client.get_historical_rates("USD", "INR", "2026-03-01", "2026-03-05")


def test_historical_all_returned_observations_before_start_returns_empty(
    client: FrankfurterClient,
) -> None:
    """Verify client returns empty dict when all returned observations precede start_date."""
    mock_data = {
        "amount": 1.0,
        "base": "EUR",
        "start_date": "2022-12-30",
        "end_date": "2022-12-30",
        "rates": {"2022-12-30": {"USD": 1.0666}},
    }
    client._session.request.return_value = make_mock_response(200, mock_data)

    series = client.get_historical_rates("EUR", "USD", "2023-01-01", "2023-01-01")
    assert series == {}


def test_historical_empty_rates_response_returns_empty(client: FrankfurterClient) -> None:
    """Verify empty 'rates' dictionary from API yields an empty historical dict."""
    mock_data = {"amount": 1.0, "base": "EUR", "rates": {}}
    client._session.request.return_value = make_mock_response(200, mock_data)

    series = client.get_historical_rates("EUR", "USD", "2023-01-01", "2023-01-05")
    assert series == {}


def test_historical_invalid_rate_on_preceding_date_rejected(client: FrankfurterClient) -> None:
    """Verify invalid rates on excluded preceding dates still fail validation loudly."""
    mock_data = {
        "amount": 1.0,
        "base": "EUR",
        "rates": {
            "2022-12-30": {"USD": -1.5},  # Corrupted rate on excluded date
            "2023-01-02": {"USD": 1.0683},
        },
    }
    client._session.request.return_value = make_mock_response(200, mock_data)

    with pytest.raises(FrankfurterResponseError, match="must be finite and strictly positive"):
        client.get_historical_rates("EUR", "USD", "2023-01-01", "2023-01-05")


def test_historical_preserves_chronological_ordering_after_filtering(
    client: FrankfurterClient,
) -> None:
    """Verify unsorted API responses stay strictly chronological after filtering."""
    mock_data = {
        "amount": 1.0,
        "base": "EUR",
        "rates": {
            "2023-01-04": {"USD": 1.0599},
            "2022-12-30": {"USD": 1.0666},
            "2023-01-03": {"USD": 1.0545},
            "2023-01-02": {"USD": 1.0683},
        },
    }
    client._session.request.return_value = make_mock_response(200, mock_data)

    series = client.get_historical_rates("EUR", "USD", "2023-01-01", "2023-01-05")
    assert list(series.keys()) == ["2023-01-02", "2023-01-03", "2023-01-04"]


def test_historical_response_date_outside_requested_range_after(client: FrankfurterClient) -> None:
    """Verify rejection when API returns dates later than end_date."""
    mock_data = {
        "amount": 1.0,
        "base": "USD",
        "rates": {
            "2026-03-01": {"INR": 86.20},
            "2026-03-06": {"INR": 86.60},  # After requested end date
        },
    }
    client._session.request.return_value = make_mock_response(200, mock_data)

    with pytest.raises(FrankfurterResponseError, match="outside the requested range"):
        client.get_historical_rates("USD", "INR", "2026-03-01", "2026-03-05")


# ---------------------------------------------------------------------------
# Validation Tests (Currency Codes & Date Ranges)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "invalid_code",
    ["US", "USDD", "12A", "", "   ", None, 123],
)
def test_invalid_currency_codes(client: FrankfurterClient, invalid_code: Any) -> None:
    """Verify that malformed currency codes raise InvalidCurrencyError immediately."""
    with pytest.raises(InvalidCurrencyError):
        client.get_latest_rate(invalid_code, "EUR")

    with pytest.raises(InvalidCurrencyError):
        client.get_latest_rate("USD", invalid_code)

    with pytest.raises(InvalidCurrencyError):
        client.get_latest_rates(invalid_code)


def test_distinguish_malformed_from_unsupported_currency(client: FrankfurterClient) -> None:
    """Verify malformed codes raise InvalidCurrencyError whereas 422 raises UnsupportedCurrencyError."""
    # Malformed syntax (length != 3)
    with pytest.raises(InvalidCurrencyError):
        client.get_latest_rate("INVALID", "EUR")

    # Well-formed 3-letter code, but unsupported by ECB (API returns 422)
    client._session.request.return_value = make_mock_response(
        422, text='{"message":"not found"}'
    )
    with pytest.raises(UnsupportedCurrencyError, match="unsupported currency"):
        client.get_latest_rate("XYZ", "EUR")


def test_invalid_date_range_inverted(client: FrankfurterClient) -> None:
    """Verify that start_date > end_date raises InvalidDateRangeError."""
    with pytest.raises(InvalidDateRangeError, match="cannot be after end date"):
        client.get_historical_rates("USD", "EUR", "2026-03-10", "2026-03-05")


def test_invalid_date_format(client: FrankfurterClient) -> None:
    """Verify that malformed date strings raise InvalidDateRangeError."""
    with pytest.raises(InvalidDateRangeError, match="Expected format is 'YYYY-MM-DD'"):
        client.get_historical_rates("USD", "EUR", "10-03-2026", "2026-03-12")


def test_future_dates(client: FrankfurterClient) -> None:
    """Verify that requesting future dates raises InvalidDateRangeError."""
    today = datetime.now(timezone.utc).date()
    future_start = (today + timedelta(days=2)).isoformat()
    future_end = (today + timedelta(days=5)).isoformat()
    with pytest.raises(InvalidDateRangeError, match="cannot be in the future"):
        client.get_historical_rates("USD", "EUR", future_start, future_end)


# ---------------------------------------------------------------------------
# Error Handling, Status Codes & Resilience Tests
# ---------------------------------------------------------------------------


def test_network_timeout(client: FrankfurterClient) -> None:
    """Verify requests.Timeout raises FrankfurterConnectionError."""
    client._session.request.side_effect = requests.exceptions.Timeout("Connection timed out")

    with pytest.raises(FrankfurterConnectionError, match="timed out"):
        client.get_latest_rate("USD", "INR")


def test_network_generic_error(client: FrankfurterClient) -> None:
    """Verify general request errors raise FrankfurterConnectionError."""
    client._session.request.side_effect = requests.exceptions.ConnectionError("DNS failure")

    with pytest.raises(FrankfurterConnectionError, match="Network error"):
        client.get_latest_rate("USD", "INR")


def test_http_400_bad_request(client: FrankfurterClient) -> None:
    """Verify HTTP 400 client error raises FrankfurterAPIError with status 400."""
    client._session.request.return_value = make_mock_response(400, text="Bad Request")

    with pytest.raises(FrankfurterAPIError) as exc_info:
        client.get_latest_rate("USD", "INR")

    assert exc_info.value.status_code == 400


def test_http_404_error(client: FrankfurterClient) -> None:
    """Verify HTTP 404 raises FrankfurterAPIError with status code 404."""
    client._session.request.return_value = make_mock_response(404, text="Not Found")

    with pytest.raises(FrankfurterAPIError) as exc_info:
        client.get_latest_rate("USD", "INR")

    assert exc_info.value.status_code == 404
    assert "not found" in str(exc_info.value).lower()


def test_malformed_json_response(client: FrankfurterClient) -> None:
    """Verify non-JSON response raises FrankfurterResponseError."""
    client._session.request.return_value = make_mock_response(200, text="<html>Gateway Error</html>")

    with pytest.raises(FrankfurterResponseError, match="Failed to decode JSON"):
        client.get_latest_rate("USD", "INR")


def test_missing_rates_key(client: FrankfurterClient) -> None:
    """Verify response missing 'rates' dictionary raises FrankfurterResponseError."""
    client._session.request.return_value = make_mock_response(200, {"amount": 1.0, "base": "USD"})

    with pytest.raises(FrankfurterResponseError, match="'rates' field is missing"):
        client.get_latest_rate("USD", "INR")


def test_missing_target_currency_in_rates(client: FrankfurterClient) -> None:
    """Verify response where target is missing from 'rates' raises FrankfurterResponseError."""
    client._session.request.return_value = make_mock_response(
        200,
        {"amount": 1.0, "base": "USD", "rates": {"EUR": 0.92}},
    )

    with pytest.raises(FrankfurterResponseError, match="not found in API response"):
        client.get_latest_rate("USD", "INR")


# ---------------------------------------------------------------------------
# Module-Level Convenience Functions Tests
# ---------------------------------------------------------------------------


@patch("src.api.frankfurter.get_default_client")
def test_module_convenience_functions(mock_get_default: MagicMock) -> None:
    """Verify module-level wrappers delegate cleanly to the default client."""
    mock_instance = MagicMock()
    mock_get_default.return_value = mock_instance

    mock_instance.get_latest_rate.return_value = 86.45
    mock_instance.get_latest_rates.return_value = {"INR": 86.45}
    mock_instance.get_historical_rates.return_value = {"2026-03-01": 86.45}
    mock_instance.get_supported_currencies.return_value = {"USD": "US Dollar"}

    assert get_latest_rate("USD", "INR") == 86.45
    assert get_latest_rates("USD") == {"INR": 86.45}
    assert get_historical_rates("USD", "INR", "2026-03-01", "2026-03-02") == {"2026-03-01": 86.45}
    assert get_supported_currencies() == {"USD": "US Dollar"}
