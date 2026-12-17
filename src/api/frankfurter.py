"""Frankfurter API Client Module.

Provides an independently testable, resilient HTTP client for European Central
Bank (ECB) daily reference rates published via the Frankfurter API.
"""

from __future__ import annotations

import math
from datetime import date, datetime, timezone
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

# ---------------------------------------------------------------------------
# Custom Exceptions Hierarchy
# ---------------------------------------------------------------------------


class FrankfurterError(Exception):
    """Base exception class for all Frankfurter API client errors."""


class InvalidCurrencyError(FrankfurterError, ValueError):
    """Raised when an invalid or malformed currency code is provided."""


class UnsupportedCurrencyError(FrankfurterError, ValueError):
    """Raised when a validly formatted 3-letter currency code is unsupported by the ECB."""


class InvalidDateRangeError(FrankfurterError, ValueError):
    """Raised when date parameters are malformed, in the future, or start > end."""


class FrankfurterAPIError(FrankfurterError):
    """Raised when the remote Frankfurter API returns an HTTP error status."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class FrankfurterConnectionError(FrankfurterError):
    """Raised when network connectivity fails, drops, or exceeds timeouts."""


class FrankfurterResponseError(FrankfurterError):
    """Raised when the API returns an unexpected, malformed, or missing payload."""


# ---------------------------------------------------------------------------
# Core Client Implementation
# ---------------------------------------------------------------------------


class FrankfurterClient:
    """Resilient client for querying reference exchange rates from Frankfurter API."""

    DEFAULT_BASE_URL: str = "https://api.frankfurter.dev/v1"
    DEFAULT_TIMEOUT: float = 10.0
    DEFAULT_RETRIES: int = 3
    DEFAULT_BACKOFF_FACTOR: float = 0.5

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_RETRIES,
        backoff_factor: float = DEFAULT_BACKOFF_FACTOR,
        session: requests.Session | None = None,
    ) -> None:
        """Initialize FrankfurterClient with configuration validation.

        Args:
            base_url: Base URL for Frankfurter API endpoints. Must start with http:// or https://.
            timeout: Default request timeout in seconds. Must be a strictly positive finite number.
            max_retries: Maximum retry attempts for transient errors (429, 5xx). Must be an int >= 0.
            backoff_factor: Exponential backoff factor for retries. Must be a finite number >= 0.
            session: Optional custom requests.Session instance for dependency injection.
                     NOTE ON RETRIES:
                     - When session is None (default): The client creates an internal Session and
                       mounts an HTTPAdapter configured with automatic retries for transient
                       statuses (429, 500, 502, 503, 504).
                     - When a custom session is supplied: The client deliberately preserves the
                       caller's session configuration, adapters, and headers without mutating them.
                       If retries are desired on a custom session, configure them prior to injection.

        Raises:
            ValueError: If any configuration parameter is invalid, out of range, or of wrong type.
        """
        self.base_url = self._validate_base_url(base_url)
        self.timeout = self._validate_timeout(timeout)
        self.max_retries = self._validate_max_retries(max_retries)
        self.backoff_factor = self._validate_backoff_factor(backoff_factor)

        if session is not None:
            self._session = session
        else:
            self._session = requests.Session()
            retry_strategy = Retry(
                total=self.max_retries,
                backoff_factor=self.backoff_factor,
                status_forcelist=[429, 500, 502, 503, 504],
                allowed_methods=["GET", "HEAD", "OPTIONS"],
                raise_on_status=False,
            )
            adapter = HTTPAdapter(max_retries=retry_strategy)
            self._session.mount("https://", adapter)
            self._session.mount("http://", adapter)

    # -----------------------------------------------------------------------
    # Public Client Methods
    # -----------------------------------------------------------------------

    def get_latest_rate(self, base: str, target: str) -> float:
        """Retrieve the latest daily reference rate for a single currency pair.

        Args:
            base: Three-letter ISO base currency code (e.g. 'EUR', 'USD').
            target: Three-letter ISO target currency code (e.g. 'INR', 'GBP').

        Returns:
            The exchange rate as a float (1 base = X target).

        Raises:
            InvalidCurrencyError: If currency codes are malformed.
            UnsupportedCurrencyError: If a currency is not supported by ECB.
            FrankfurterConnectionError: If network fails or times out.
            FrankfurterAPIError: If API responds with an HTTP error.
            FrankfurterResponseError: If rate data is missing, non-positive, or non-finite.
        """
        clean_base = self._validate_currency(base, "base")
        clean_target = self._validate_currency(target, "target")

        # Identity exchange rate (1.0) requires no external call
        if clean_base == clean_target:
            return 1.0

        endpoint = f"{self.base_url}/latest"
        params = {"base": clean_base, "symbols": clean_target}
        payload = self._request("GET", endpoint, params=params)

        rates = payload.get("rates")
        if not isinstance(rates, dict):
            raise FrankfurterResponseError("Malformed API response: 'rates' field is missing or not a dictionary.")

        if clean_target not in rates:
            raise FrankfurterResponseError(
                f"Requested target rate '{clean_target}' not found in API response for base '{clean_base}'."
            )

        return self._validate_rate_value(rates[clean_target], clean_target)

    def get_latest_rates(self, base: str) -> dict[str, float]:
        """Retrieve all available latest reference rates for a given base currency.

        Args:
            base: Three-letter ISO base currency code.

        Returns:
            Dictionary mapping target currency codes to exchange rates.

        Raises:
            InvalidCurrencyError: If currency code is malformed.
            UnsupportedCurrencyError: If base currency is not supported by ECB.
            FrankfurterConnectionError: If network fails or times out.
            FrankfurterAPIError: If API responds with an HTTP error.
            FrankfurterResponseError: If rates data is missing or malformed.
        """
        clean_base = self._validate_currency(base, "base")
        endpoint = f"{self.base_url}/latest"
        params = {"base": clean_base}
        payload = self._request("GET", endpoint, params=params)

        rates = payload.get("rates")
        if not isinstance(rates, dict):
            raise FrankfurterResponseError("Malformed API response: 'rates' field is missing or not a dictionary.")

        validated_rates: dict[str, float] = {}
        for curr, rate in rates.items():
            validated_rates[str(curr)] = self._validate_rate_value(rate, str(curr))

        return validated_rates

    def get_historical_rates(
        self,
        base: str,
        target: str,
        start_date: str | date,
        end_date: str | date,
    ) -> dict[str, float]:
        """Retrieve historical daily reference rates within a date range.

        Args:
            base: Three-letter ISO base currency code.
            target: Three-letter ISO target currency code.
            start_date: Start date (YYYY-MM-DD string or datetime.date).
            end_date: End date (YYYY-MM-DD string or datetime.date).

        Returns:
            Dictionary sorted by date string (YYYY-MM-DD) mapping to exchange rates strictly
            within [start_date..end_date]. Any preceding reference-rate observations returned by
            Frankfurter when start_date falls on a weekend or bank holiday are validated and
            excluded.

        Raises:
            InvalidCurrencyError: If currency codes are malformed.
            UnsupportedCurrencyError: If currency is not supported by ECB.
            InvalidDateRangeError: If dates are invalid or start > end.
            FrankfurterConnectionError: If network fails or times out.
            FrankfurterAPIError: If API responds with an HTTP error.
            FrankfurterResponseError: If rates data is missing, later than end_date, or malformed.
        """
        clean_base = self._validate_currency(base, "base")
        clean_target = self._validate_currency(target, "target")
        start_str, end_str = self._validate_date_range(start_date, end_date)
        start_obj = self._parse_date(start_str, "start_date")
        end_obj = self._parse_date(end_str, "end_date")

        endpoint = f"{self.base_url}/{start_str}..{end_str}"
        params = {"base": clean_base, "symbols": clean_target}
        payload = self._request("GET", endpoint, params=params)

        rates_data = payload.get("rates")
        if not isinstance(rates_data, dict):
            raise FrankfurterResponseError("Malformed API response: 'rates' field is missing or not a dictionary.")

        historical_series: dict[str, float] = {}
        for date_key in sorted(rates_data.keys()):
            # Validate response date key format
            try:
                date_key_obj = self._parse_date(date_key, "historical date key")
            except InvalidDateRangeError as exc:
                raise FrankfurterResponseError(
                    f"Invalid date format in historical response key: '{date_key}'."
                ) from exc

            # Reject dates strictly later than the requested end_date
            if date_key_obj > end_obj:
                raise FrankfurterResponseError(
                    f"Historical response contains date '{date_key}' outside the requested range [{start_str}..{end_str}]."
                )

            day_rates = rates_data[date_key]
            if isinstance(day_rates, dict) and clean_target in day_rates:
                validated_rate = self._validate_rate_value(
                    day_rates[clean_target], clean_target, date_key
                )
                # Frankfurter shifts weekend/holiday start_date back to the prior ECB
                # fixing date; exclude preceding dates after validating payload integrity.
                if date_key_obj < start_obj:
                    continue
                historical_series[date_key] = validated_rate

        return historical_series

    def get_supported_currencies(self) -> dict[str, str]:
        """Retrieve all currencies supported by the European Central Bank feed.

        Returns:
            Dictionary mapping currency codes to currency names (e.g. {'EUR': 'Euro'}).

        Raises:
            FrankfurterConnectionError: If network fails or times out.
            FrankfurterAPIError: If API responds with an HTTP error.
            FrankfurterResponseError: If currencies payload is malformed.
        """
        endpoint = f"{self.base_url}/currencies"
        payload = self._request("GET", endpoint)

        if not isinstance(payload, dict) or not payload:
            raise FrankfurterResponseError("Malformed API response from /currencies endpoint.")

        return {str(code): str(name) for code, name in payload.items()}

    def close(self) -> None:
        """Close the underlying requests session."""
        self._session.close()

    # -----------------------------------------------------------------------
    # Internal Helpers
    # -----------------------------------------------------------------------

    def _request(
        self,
        method: str,
        url: str,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute an HTTP request with error handling and status code checking."""
        try:
            response = self._session.request(
                method=method,
                url=url,
                params=params,
                timeout=self.timeout,
            )
        except requests.exceptions.Timeout as exc:
            raise FrankfurterConnectionError(f"Request to {url} timed out after {self.timeout}s.") from exc
        except requests.exceptions.RequestException as exc:
            raise FrankfurterConnectionError(f"Network error while connecting to {url}: {exc}") from exc

        # Handle permanent 4xx client errors (not retried)
        if response.status_code == 404:
            raise FrankfurterAPIError(f"Frankfurter resource not found: {url}", status_code=404)
        if response.status_code == 422:
            raise UnsupportedCurrencyError(
                f"Frankfurter unprocessable request (unsupported currency or invalid parameters): {response.text}"
            )
        if 400 <= response.status_code < 500:
            raise FrankfurterAPIError(
                f"Client error from Frankfurter API ({response.status_code}): {response.text}",
                status_code=response.status_code,
            )

        # Handle 5xx server errors after retries exhausted
        if 500 <= response.status_code < 600:
            raise FrankfurterAPIError(
                f"Server error from Frankfurter API ({response.status_code}): {response.text}",
                status_code=response.status_code,
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise FrankfurterResponseError(f"Failed to decode JSON from {url}: {response.text[:200]}") from exc

        if not isinstance(data, dict):
            raise FrankfurterResponseError(f"Unexpected JSON format from {url}. Expected dictionary.")

        return data

    @staticmethod
    def _validate_base_url(url: Any) -> str:
        """Validate base URL format."""
        if not isinstance(url, str) or not url.strip():
            raise ValueError("base_url must be a non-empty string.")
        cleaned = url.strip().rstrip("/")
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError(f"base_url must start with 'http://' or 'https://', got '{url}'.")
        return cleaned

    @staticmethod
    def _validate_timeout(timeout: Any) -> float:
        """Validate timeout value."""
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            raise ValueError(f"timeout must be a positive number, got {type(timeout).__name__}.")  # noqa: TRY004
        val = float(timeout)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"timeout must be a strictly positive finite number, got {timeout}.")
        return val

    @staticmethod
    def _validate_max_retries(retries: Any) -> int:
        """Validate max_retries value."""
        if isinstance(retries, bool) or not isinstance(retries, int):
            raise ValueError(f"max_retries must be an integer, got {type(retries).__name__}.")  # noqa: TRY004
        if retries < 0:
            raise ValueError(f"max_retries must be non-negative, got {retries}.")
        return retries

    @staticmethod
    def _validate_backoff_factor(factor: Any) -> float:
        """Validate backoff_factor value."""
        if isinstance(factor, bool) or not isinstance(factor, (int, float)):
            raise ValueError(f"backoff_factor must be a number, got {type(factor).__name__}.")  # noqa: TRY004
        val = float(factor)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"backoff_factor must be a non-negative finite number, got {factor}.")
        return val

    @staticmethod
    def _validate_rate_value(value: Any, currency: str, date_context: str | None = None) -> float:
        """Validate that an exchange rate value is a finite, strictly positive float."""
        ctx = f" for date '{date_context}'" if date_context else ""
        try:
            rate = float(value)
        except (ValueError, TypeError) as exc:
            raise FrankfurterResponseError(
                f"Non-numeric rate value received for '{currency}'{ctx}: {value}"
            ) from exc

        if not math.isfinite(rate) or rate <= 0.0:
            raise FrankfurterResponseError(
                f"Exchange rate for '{currency}'{ctx} must be finite and strictly positive, got: {rate}"
            )
        return rate

    @staticmethod
    def _validate_currency(code: Any, field_name: str) -> str:
        """Validate and normalize a 3-letter currency code."""
        if not isinstance(code, str):
            raise InvalidCurrencyError(
                f"{field_name.capitalize()} currency code must be a string, got {type(code).__name__}."
            )

        cleaned = code.strip().upper()
        if len(cleaned) != 3 or not cleaned.isalpha():
            raise InvalidCurrencyError(
                f"Invalid {field_name} currency code '{code}'. Must be a 3-letter alphabetic ISO code (e.g. 'USD', 'EUR')."
            )
        return cleaned

    @staticmethod
    def _validate_date_range(
        start_date: str | date,
        end_date: str | date,
    ) -> tuple[str, str]:
        """Validate date bounds and return ISO-formatted date strings."""
        parsed_start = FrankfurterClient._parse_date(start_date, "start_date")
        parsed_end = FrankfurterClient._parse_date(end_date, "end_date")

        if parsed_start > parsed_end:
            raise InvalidDateRangeError(f"Start date ({parsed_start}) cannot be after end date ({parsed_end}).")

        today = datetime.now(timezone.utc).date()
        if parsed_start > today or parsed_end > today:
            raise InvalidDateRangeError("Date range cannot be in the future.")

        return parsed_start.isoformat(), parsed_end.isoformat()

    @staticmethod
    def _parse_date(date_val: str | date, field_name: str) -> date:
        """Parse string or date instance into a valid datetime.date object."""
        if isinstance(date_val, date):
            return date_val

        if not isinstance(date_val, str):
            raise InvalidDateRangeError(f"{field_name} must be a YYYY-MM-DD string or datetime.date instance.")

        try:
            return datetime.strptime(date_val.strip(), "%Y-%m-%d").replace(tzinfo=timezone.utc).date()
        except ValueError as exc:
            raise InvalidDateRangeError(
                f"Invalid {field_name} format '{date_val}'. Expected format is 'YYYY-MM-DD'."
            ) from exc


# ---------------------------------------------------------------------------
# Module-Level Convenience Functions
# ---------------------------------------------------------------------------

_default_client: FrankfurterClient | None = None


def get_default_client() -> FrankfurterClient:
    """Retrieve or initialize the process-wide default FrankfurterClient instance."""
    global _default_client
    if _default_client is None:
        _default_client = FrankfurterClient()
    return _default_client


def get_latest_rate(base: str, target: str) -> float:
    """Convenience function to get the latest rate using the default client."""
    return get_default_client().get_latest_rate(base, target)


def get_latest_rates(base: str) -> dict[str, float]:
    """Convenience function to get all latest rates for a base currency using the default client."""
    return get_default_client().get_latest_rates(base)


def get_historical_rates(
    base: str,
    target: str,
    start_date: str | date,
    end_date: str | date,
) -> dict[str, float]:
    """Convenience function to get historical rates within a range using the default client."""
    return get_default_client().get_historical_rates(base, target, start_date, end_date)


def get_supported_currencies() -> dict[str, str]:
    """Convenience function to get supported currencies using the default client."""
    return get_default_client().get_supported_currencies()
