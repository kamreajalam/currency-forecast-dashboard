"""Time-Series Feature Engineering Module.

Provides observation-window feature extraction (lags, rolling statistics, rate changes)
and immutable structured datasets for currency forecasting models without lookahead leakage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

from src.ml.dataset import InsufficientDataError, TimeSeriesDataset

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_LOOKBACK: int = 3

FEATURE_NAMES: tuple[str, ...] = (
    "lag_1",
    "lag_2",
    "lag_3",
    "rolling_mean_3",
    "rolling_std_3",
    "rate_change",
    "rate_pct_change",
)


# ---------------------------------------------------------------------------
# Custom Exceptions Hierarchy
# ---------------------------------------------------------------------------


class FeatureError(Exception):
    """Base exception for all feature engineering errors."""


class InsufficientHistoryError(FeatureError, InsufficientDataError):
    """Raised when available observations are insufficient for the requested feature lookback."""


# ---------------------------------------------------------------------------
# Structured Feature Dataset
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureDataset:
    """Immutable tabular container for engineered time-series features and aligned target rates.

    Attributes:
        dates: Calendar dates of the target observations (chronological).
        feature_names: Names of all engineered feature columns.
        feature_rows: Matrix of feature values (N_samples x N_features).
        target_rates: Target exchange rates aligned with each feature row.
        source_currency: ISO-4217 base/source currency code.
        target_currency: ISO-4217 target/quote currency code.
    """

    dates: tuple[date, ...]
    feature_names: tuple[str, ...]
    feature_rows: tuple[tuple[float, ...], ...]
    target_rates: tuple[float, ...]
    source_currency: str
    target_currency: str

    def __post_init__(self) -> None:
        """Validate structural integrity and internal consistency of the feature dataset."""
        n_samples = len(self.dates)
        if len(self.feature_rows) != n_samples:
            raise ValueError(
                f"Sample count mismatch: {len(self.feature_rows)} feature rows vs {n_samples} dates."
            )
        if len(self.target_rates) != n_samples:
            raise ValueError(
                f"Sample count mismatch: {len(self.target_rates)} target rates vs {n_samples} dates."
            )

        n_features = len(self.feature_names)
        for idx, row in enumerate(self.feature_rows):
            if len(row) != n_features:
                raise ValueError(
                    f"Row {idx} feature count ({len(row)}) does not match feature_names count ({n_features})."
                )
            for f_idx, val in enumerate(row):
                if not math.isfinite(val):
                    raise ValueError(
                        f"Non-finite feature value ({val}) detected at row {idx}, feature {self.feature_names[f_idx]}."
                    )

        for idx, target in enumerate(self.target_rates):
            if not math.isfinite(target) or target <= 0.0:
                raise ValueError(
                    f"Target rate at row {idx} must be finite and strictly positive, got {target}."
                )

        if not self.source_currency or not isinstance(self.source_currency, str):
            raise ValueError("source_currency must be a non-empty string.")
        if not self.target_currency or not isinstance(self.target_currency, str):
            raise ValueError("target_currency must be a non-empty string.")

    def __len__(self) -> int:
        """Return the number of feature rows (samples)."""
        return len(self.dates)

    @property
    def X(self) -> tuple[tuple[float, ...], ...]:
        """Feature matrix compatible with standard estimator conventions (samples x features)."""
        return self.feature_rows

    @property
    def y(self) -> tuple[float, ...]:
        """Target vector compatible with standard estimator conventions (samples)."""
        return self.target_rates

    @property
    def shape(self) -> tuple[int, int]:
        """Return the shape of the feature matrix (n_samples, n_features)."""
        return len(self.dates), len(self.feature_names)

    def to_features_and_targets(
        self,
    ) -> tuple[tuple[tuple[float, ...], ...], tuple[float, ...]]:
        """Return feature matrix X and target vector y as a tuple."""
        return self.feature_rows, self.target_rates


# ---------------------------------------------------------------------------
# Feature Engineering Computation Engine
# ---------------------------------------------------------------------------


def _compute_sample_stdev(values: tuple[float, ...]) -> float:
    """Compute sample standard deviation using Bessel's correction (ddof=1).

    Formula:
        s = sqrt( (1 / (N - 1)) * sum_{i=1}^N (x_i - mean)^2 )

    Convention:
        Uses N - 1 degrees of freedom (ddof=1), consistent with sample statistics
        and pandas Series.rolling(3).std().

    Args:
        values: Sequence of numeric values (must have len >= 2).

    Returns:
        Sample standard deviation as a finite non-negative float.
    """
    n = len(values)
    if n < 2:
        return 0.0
    mean_val = sum(values) / n
    variance = sum((x - mean_val) ** 2 for x in values) / (n - 1)
    return float(math.sqrt(max(0.0, variance)))


def build_feature_dataset(
    dataset: TimeSeriesDataset,
    lookback: int = DEFAULT_LOOKBACK,
) -> FeatureDataset:
    """Extract observation-window time-series features without lookahead leakage.

    Features generated per observation t (for t >= lookback):
        - lag_1: rate[t-1]
        - lag_2: rate[t-2]
        - lag_3: rate[t-3]
        - rolling_mean_3: Arithmetic mean of rate[t-3:t]
        - rolling_std_3: Sample standard deviation (ddof=1) of rate[t-3:t]
        - rate_change: rate[t-1] - rate[t-2]
        - rate_pct_change: ((rate[t-1] - rate[t-2]) / rate[t-2]) * 100

    Guarantees:
        - Target rate[t] and date[t] are never used in computing features for row t.
        - Observation-based rolling windows: natural calendar gaps (weekends, holidays)
          are preserved without synthetic fabrication.
        - Chronological monotonicity: features strictly precede targets.

    Args:
        dataset: Source TimeSeriesDataset.
        lookback: Minimum number of historical observations required (default: 3).

    Returns:
        Immutable FeatureDataset containing feature rows, targets, and target dates.

    Raises:
        TypeError: If dataset is not a TimeSeriesDataset instance.
        ValueError: If lookback is not an integer >= 3.
        InsufficientHistoryError: If dataset contains fewer than lookback + 1 observations.
    """
    if not isinstance(dataset, TimeSeriesDataset):
        raise TypeError(f"Expected TimeSeriesDataset, got {type(dataset).__name__}.")

    if isinstance(lookback, bool) or not isinstance(lookback, int) or lookback < DEFAULT_LOOKBACK:
        raise ValueError(
            f"lookback must be an integer >= {DEFAULT_LOOKBACK}, got {lookback!r}."
        )

    n_observations = len(dataset)
    min_required = lookback + 1
    if n_observations < min_required:
        raise InsufficientHistoryError(
            f"Insufficient history for feature extraction: dataset has {n_observations} observations, "
            f"but at least {min_required} are required for lookback={lookback} (to form at least 1 feature row)."
        )

    dates = dataset.dates
    rates = dataset.rates

    # Validate chronological strictly increasing order
    for idx in range(1, len(dates)):
        if dates[idx] <= dates[idx - 1]:
            raise ValueError(
                f"Dataset dates must be strictly monotonically increasing: "
                f"date at {idx - 1} ({dates[idx - 1]}) >= date at {idx} ({dates[idx]})."
            )

    feature_dates: list[date] = []
    feature_rows: list[tuple[float, ...]] = []
    target_rates: list[float] = []

    for t in range(lookback, n_observations):
        target_date = dates[t]
        target_rate = rates[t]

        # Observations strictly available prior to target observation t
        lag_1 = rates[t - 1]
        lag_2 = rates[t - 2]
        lag_3 = rates[t - 3]

        # 3-step historical window: rate[t-3:t]
        window_3 = (lag_3, lag_2, lag_1)

        rolling_mean_3 = sum(window_3) / 3.0
        rolling_std_3 = _compute_sample_stdev(window_3)

        rate_change = lag_1 - lag_2
        rate_pct_change = (rate_change / lag_2) * 100.0

        row = (
            lag_1,
            lag_2,
            lag_3,
            rolling_mean_3,
            rolling_std_3,
            rate_change,
            rate_pct_change,
        )

        feature_dates.append(target_date)
        feature_rows.append(row)
        target_rates.append(target_rate)

    return FeatureDataset(
        dates=tuple(feature_dates),
        feature_names=FEATURE_NAMES,
        feature_rows=tuple(feature_rows),
        target_rates=tuple(target_rates),
        source_currency=dataset.source_currency,
        target_currency=dataset.target_currency,
    )


# Alias for intuitive caller discovery
extract_features = build_feature_dataset
