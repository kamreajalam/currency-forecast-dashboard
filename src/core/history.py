"""Historical Exchange Rate Data Layer.

Provides structured, chronologically ordered historical Forex exchange rate
series from the underlying Frankfurter API client.

Architectural Note on JSON Deserialization:
Under standard RFC 8259 JSON decoding, duplicate keys within an object are resolved
by Python's dictionary constructor (last-write-wins). The HistoricalRateService
receives a Python dictionary (`dict[str, float]`) from the API client. At this domain
layer, the service guarantees that all observations in the final series have strictly
unique, strictly monotonically increasing dates (date[0] < date[1] < ... < date[n])
and fall strictly within the requested interval.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Any

from src.api.frankfurter import (
    FrankfurterClient,
    get_default_client,
)

# ---------------------------------------------------------------------------
# Custom Exceptions Hierarchy
# ---------------------------------------------------------------------------


class HistoricalDataError(Exception):
    """Base exception for errors originating in the historical data layer."""


class EmptyHistoricalDataError(HistoricalDataError, ValueError):
    """Raised when no historical observations are available for the requested range."""


# ---------------------------------------------------------------------------
# Structured Time-Series Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HistoricalObservation:
    """A single exchange rate observation on a specific calendar date."""

    date: date
    rate: float


@dataclass(frozen=True)
class HistoricalRateSeries:
    """Immutable time-series containing historical exchange rate observations."""

    source_currency: str
    target_currency: str
    start_date: date
    end_date: date
    observations: tuple[HistoricalObservation, ...]

    def __len__(self) -> int:
        """Return the number of observations in the series."""
        return len(self.observations)

    @property
    def dates(self) -> tuple[date, ...]:
        """Return all observation dates in chronological order."""
        return tuple(obs.date for obs in self.observations)

    @property
    def rates(self) -> tuple[float, ...]:
        """Return all observation exchange rates in chronological order."""
        return tuple(obs.rate for obs in self.observations)


# ---------------------------------------------------------------------------
# Core Historical Rate Service
# ---------------------------------------------------------------------------


class HistoricalRateService:
    """Domain service for retrieving, validating, and structuring historical Forex rates."""

    def __init__(self, client: FrankfurterClient | None = None) -> None:
        """Initialize HistoricalRateService with dependency injection.

        Args:
            client: Optional FrankfurterClient instance. If None, default client is used.
        """
        self._client = client if client is not None else get_default_client()

    @property
    def client(self) -> FrankfurterClient:
        """Return the underlying FrankfurterClient instance."""
        return self._client

    def get_historical_series(
        self,
        source_currency: str,
        target_currency: str,
        start_date: str | date,
        end_date: str | date,
    ) -> HistoricalRateSeries:
        """Retrieve and validate historical exchange rates within a date interval.

        Args:
            source_currency: Three-letter ISO base/source currency code.
            target_currency: Three-letter ISO quote/target currency code.
            start_date: Start date (YYYY-MM-DD string or datetime.date).
            end_date: End date (YYYY-MM-DD string or datetime.date).

        Returns:
            HistoricalRateSeries with observations sorted in strict chronological order.

        Raises:
            EmptyHistoricalDataError: If the API returns zero observations for the requested period.
            HistoricalDataError: If rates are non-positive, non-finite, out of interval, or duplicated.
            InvalidCurrencyError: If currency codes are malformed.
            UnsupportedCurrencyError: If a currency is not supported by the provider.
            InvalidDateRangeError: If dates are invalid or start_date > end_date.
            FrankfurterConnectionError: If network connectivity fails.
            FrankfurterAPIError: If the remote API returns an HTTP error.
            FrankfurterResponseError: If the API payload is malformed.
        """
        norm_source = str(source_currency).strip().upper()
        norm_target = str(target_currency).strip().upper()

        parsed_start = self._parse_date(start_date, "start_date")
        parsed_end = self._parse_date(end_date, "end_date")

        # Delegate query and network resilience to the Frankfurter API client
        raw_rates = self._client.get_historical_rates(
            norm_source,
            norm_target,
            parsed_start,
            parsed_end,
        )

        if not raw_rates:
            raise EmptyHistoricalDataError(
                f"No historical exchange rate observations found for {norm_source}/{norm_target} "
                f"between {parsed_start.isoformat()} and {parsed_end.isoformat()}."
            )

        # Parse and validate each observation
        observations_list: list[HistoricalObservation] = []
        seen_dates: set[date] = set()

        for date_key in raw_rates:
            obs_date = self._parse_date(date_key, "observation date")

            # Strict interval bounding check
            if obs_date < parsed_start or obs_date > parsed_end:
                raise HistoricalDataError(
                    f"Observation date {obs_date.isoformat()} falls outside requested interval "
                    f"[{parsed_start.isoformat()}..{parsed_end.isoformat()}]."
                )

            # Strict date uniqueness check
            if obs_date in seen_dates:
                raise HistoricalDataError(f"Duplicate observation date encountered: {obs_date.isoformat()}")
            seen_dates.add(obs_date)

            rate_val = raw_rates[date_key]
            validated_rate = self._validate_rate(rate_val, obs_date)
            observations_list.append(HistoricalObservation(date=obs_date, rate=validated_rate))

        # Enforce strict chronological ordering
        observations_list.sort(key=lambda obs: obs.date)

        # Verify strict monotonicity (d[0] < d[1] < ... < d[n])
        for i in range(len(observations_list) - 1):
            if observations_list[i].date >= observations_list[i + 1].date:
                raise HistoricalDataError(
                    f"Chronological sequence violation: {observations_list[i].date} >= {observations_list[i + 1].date}"
                )

        return HistoricalRateSeries(
            source_currency=norm_source,
            target_currency=norm_target,
            start_date=parsed_start,
            end_date=parsed_end,
            observations=tuple(observations_list),
        )

    @staticmethod
    def _validate_rate(rate: Any, obs_date: date) -> float:
        """Validate that an exchange rate observation is finite and strictly positive."""
        if isinstance(rate, bool) or not isinstance(rate, (int, float)):
            raise HistoricalDataError(
                f"Exchange rate for date {obs_date.isoformat()} must be numeric, got {type(rate).__name__}."
            )

        val = float(rate)
        if not math.isfinite(val) or val <= 0.0:
            raise HistoricalDataError(
                f"Exchange rate for date {obs_date.isoformat()} must be finite and strictly positive, got: {rate}"
            )
        return val

    @staticmethod
    def _parse_date(val: str | date, field_name: str) -> date:
        """Parse string or date instance into a valid datetime.date object using ISO format."""
        if isinstance(val, date):
            return val

        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{field_name} must be a YYYY-MM-DD string or datetime.date instance.")

        try:
            return date.fromisoformat(val.strip())
        except ValueError as exc:
            raise ValueError(
                f"Invalid {field_name} format '{val}'. Expected format is 'YYYY-MM-DD'."
            ) from exc
