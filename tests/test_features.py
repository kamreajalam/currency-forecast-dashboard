"""Unit tests for time-series feature engineering module (Phase 2C)."""

from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Any

import pytest

from src.ml.dataset import InsufficientDataError, TimeSeriesDataset
from src.ml.features import (
    DEFAULT_LOOKBACK,
    FEATURE_NAMES,
    FeatureDataset,
    FeatureError,
    InsufficientHistoryError,
    build_feature_dataset,
    extract_features,
)

# ---------------------------------------------------------------------------
# Test Helpers
# ---------------------------------------------------------------------------


def make_dataset(
    rates: tuple[float, ...],
    dates: tuple[date, ...] | None = None,
    start_date: date = date(2026, 3, 1),
    source: str = "EUR",
    target: str = "USD",
) -> TimeSeriesDataset:
    """Create a TimeSeriesDataset with specified rates and dates."""
    if dates is None:
        dates = tuple(start_date + timedelta(days=i) for i in range(len(rates)))
    return TimeSeriesDataset(
        dates=dates,
        rates=rates,
        source_currency=source,
        target_currency=target,
    )


def test_default_lookback_constant() -> None:
    """Verify DEFAULT_LOOKBACK is defined as 3."""
    assert DEFAULT_LOOKBACK == 3


# ---------------------------------------------------------------------------
# 1. Feature Calculations Accuracy Tests
# ---------------------------------------------------------------------------


def test_feature_calculations_exact_values() -> None:
    """Verify exact mathematical correctness for lags, rolling mean, std, and changes."""
    # 5 observations: indices 0, 1, 2, 3, 4
    rates = (10.0, 12.0, 15.0, 20.0, 25.0)
    dataset = make_dataset(rates)

    feat_ds = build_feature_dataset(dataset, lookback=3)

    assert len(feat_ds) == 2  # indices 3 and 4
    assert feat_ds.feature_names == FEATURE_NAMES

    # --- Sample 0 (corresponds to observation index t=3, target = 20.0) ---
    # History window: rates[0:3] = (10.0, 12.0, 15.0)
    row_0 = feat_ds.feature_rows[0]
    lag_1, lag_2, lag_3, r_mean, r_std, r_change, r_pct_change = row_0

    assert lag_1 == 15.0
    assert lag_2 == 12.0
    assert lag_3 == 10.0

    # Rolling mean: (10 + 12 + 15) / 3 = 37 / 3 ≈ 12.333333
    assert r_mean == pytest.approx(37.0 / 3.0)

    # Rolling std (ddof=1): variance = sum((x - mean)^2) / 2 = (49/9 + 1/9 + 64/9) / 2 = 19/3
    expected_std_0 = math.sqrt(19.0 / 3.0)
    assert r_std == pytest.approx(expected_std_0)

    # Rate change: rate[t-1] - rate[t-2] = 15.0 - 12.0 = 3.0
    assert r_change == pytest.approx(3.0)

    # Rate pct change: (3.0 / 12.0) * 100 = 25.0%
    assert r_pct_change == pytest.approx(25.0)

    # Target rate: rate[3] = 20.0
    assert feat_ds.target_rates[0] == 20.0

    # --- Sample 1 (corresponds to observation index t=4, target = 25.0) ---
    # History window: rates[1:4] = (12.0, 15.0, 20.0)
    row_1 = feat_ds.feature_rows[1]
    lag_1_b, lag_2_b, lag_3_b, r_mean_b, r_std_b, r_change_b, r_pct_change_b = row_1

    assert lag_1_b == 20.0
    assert lag_2_b == 15.0
    assert lag_3_b == 12.0
    assert r_mean_b == pytest.approx(47.0 / 3.0)

    expected_std_1 = math.sqrt(49.0 / 3.0)
    assert r_std_b == pytest.approx(expected_std_1)
    assert r_change_b == pytest.approx(5.0)
    assert r_pct_change_b == pytest.approx((5.0 / 15.0) * 100.0)
    assert feat_ds.target_rates[1] == 25.0


def test_rolling_std_zero_variance() -> None:
    """When historical window has identical values, rolling standard deviation must be 0.0."""
    rates = (1.0850, 1.0850, 1.0850, 1.0900)
    dataset = make_dataset(rates)

    feat_ds = build_feature_dataset(dataset, lookback=3)
    assert len(feat_ds) == 1

    _, _, _, r_mean, r_std, r_change, r_pct_change = feat_ds.feature_rows[0]
    assert r_mean == 1.0850
    assert r_std == 0.0
    assert r_change == 0.0
    assert r_pct_change == 0.0


# ---------------------------------------------------------------------------
# 2. Data Leakage Prevention Guarantee
# ---------------------------------------------------------------------------


def test_no_target_leakage() -> None:
    """Prove that altering the target observation value has zero effect on its feature row."""
    rates_a = (80.0, 81.0, 82.0, 85.0)  # target = 85.0
    rates_b = (80.0, 81.0, 82.0, 999.0)  # target = 999.0

    ds_a = make_dataset(rates_a)
    ds_b = make_dataset(rates_b)

    feat_a = build_feature_dataset(ds_a, lookback=3)
    feat_b = build_feature_dataset(ds_b, lookback=3)

    # Feature rows must be IDENTICAL because only t-1, t-2, t-3 are used
    assert feat_a.feature_rows[0] == feat_b.feature_rows[0]

    # Target values reflect their respective ground truth
    assert feat_a.target_rates[0] == 85.0
    assert feat_b.target_rates[0] == 999.0


# ---------------------------------------------------------------------------
# 3. Calendar Alignment & Gaps Handling
# ---------------------------------------------------------------------------


def test_target_dates_alignment_and_no_calendar_fabrication() -> None:
    """Verify target dates match target observations and calendar gaps (weekends) are preserved."""
    # Fri, Mon, Tue, Wed (skipping Sat 2026-03-07 and Sun 2026-03-08)
    custom_dates = (
        date(2026, 3, 6),   # Friday
        date(2026, 3, 9),   # Monday
        date(2026, 3, 10),  # Tuesday
        date(2026, 3, 11),  # Wednesday
    )
    rates = (1.080, 1.085, 1.090, 1.095)
    dataset = make_dataset(rates, dates=custom_dates)

    feat_ds = build_feature_dataset(dataset, lookback=3)

    assert len(feat_ds) == 1
    # Target date corresponds strictly to Wednesday 2026-03-11
    assert feat_ds.dates == (date(2026, 3, 11),)
    assert feat_ds.target_rates == (1.095,)

    # Saturday and Sunday dates were NOT fabricated
    assert date(2026, 3, 7) not in feat_ds.dates
    assert date(2026, 3, 8) not in feat_ds.dates

    # Window was formed by sequence indices (1.080, 1.085, 1.090)
    assert feat_ds.feature_rows[0][0] == 1.090  # lag_1 = Tuesday
    assert feat_ds.feature_rows[0][1] == 1.085  # lag_2 = Monday
    assert feat_ds.feature_rows[0][2] == 1.080  # lag_3 = Friday


# ---------------------------------------------------------------------------
# 4. FeatureDataset Structure, Immutability & Interfaces
# ---------------------------------------------------------------------------


def test_feature_dataset_immutability_and_properties() -> None:
    """Verify FeatureDataset properties, helper methods, and frozen immutability."""
    rates = (10.0, 11.0, 12.0, 13.0, 14.0)
    dataset = make_dataset(rates)

    feat_ds = build_feature_dataset(dataset)

    assert feat_ds.shape == (2, len(FEATURE_NAMES))
    assert feat_ds.X == feat_ds.feature_rows
    assert feat_ds.y == feat_ds.target_rates
    assert feat_ds.source_currency == "EUR"
    assert feat_ds.target_currency == "USD"

    X, y = feat_ds.to_features_and_targets()
    assert X == feat_ds.feature_rows
    assert y == feat_ds.target_rates

    # Attempting to mutate frozen dataclass must raise AttributeError
    with pytest.raises(AttributeError):
        feat_ds.target_rates = (0.0,)  # type: ignore[misc]


def test_extract_features_alias() -> None:
    """Verify extract_features is an exact functional alias for build_feature_dataset."""
    rates = (1.0, 2.0, 3.0, 4.0)
    dataset = make_dataset(rates)

    ds_1 = build_feature_dataset(dataset)
    ds_2 = extract_features(dataset)

    assert ds_1.feature_rows == ds_2.feature_rows
    assert ds_1.target_rates == ds_2.target_rates


# ---------------------------------------------------------------------------
# 5. Boundary Conditions and Error Handling
# ---------------------------------------------------------------------------


def test_insufficient_history_rejected() -> None:
    """Dataset with fewer than lookback + 1 observations must raise InsufficientHistoryError."""
    # 3 observations is insufficient for lookback=3 (needs at least 4 to yield 1 sample)
    dataset = make_dataset((85.0, 86.0, 87.0))

    with pytest.raises(InsufficientHistoryError, match="Insufficient history"):
        build_feature_dataset(dataset, lookback=3)

    assert issubclass(InsufficientHistoryError, (FeatureError, InsufficientDataError, ValueError))


@pytest.mark.parametrize("invalid_lookback", [0, 1, 2, -1, 2.5, True, False, "3", None])
def test_invalid_lookback_rejected(invalid_lookback: Any) -> None:
    """lookback must be an integer >= 3."""
    dataset = make_dataset((10.0, 11.0, 12.0, 13.0, 14.0))

    with pytest.raises(ValueError, match="lookback must be an integer"):
        build_feature_dataset(dataset, lookback=invalid_lookback)


def test_invalid_dataset_type_rejected() -> None:
    """Passing a non-TimeSeriesDataset input must raise TypeError."""
    with pytest.raises(TypeError, match="Expected TimeSeriesDataset"):
        build_feature_dataset([10.0, 11.0, 12.0, 13.0])  # type: ignore[arg-type]


def test_non_monotonic_dates_rejected() -> None:
    """Dataset with unordered or non-strictly increasing dates must raise ValueError."""
    rates = (10.0, 11.0, 12.0, 13.0)
    # Non-monotonic dates: date[2] >= date[3]
    dates = (
        date(2026, 3, 1),
        date(2026, 3, 2),
        date(2026, 3, 5),
        date(2026, 3, 4),  # backwards
    )
    dataset = TimeSeriesDataset(
        dates=dates,
        rates=rates,
        source_currency="EUR",
        target_currency="USD",
    )

    with pytest.raises(ValueError, match="strictly monotonically increasing"):
        build_feature_dataset(dataset)


def test_feature_dataset_post_init_validation() -> None:
    """FeatureDataset internal validation catches mismatched dimensions and invalid elements."""
    # Row length mismatch
    with pytest.raises(ValueError, match="feature count"):
        FeatureDataset(
            dates=(date(2026, 3, 4),),
            feature_names=("f1", "f2"),
            feature_rows=((1.0,),),  # length 1 != 2
            target_rates=(1.0,),
            source_currency="EUR",
            target_currency="USD",
        )

    # Sample length mismatch
    with pytest.raises(ValueError, match="Sample count mismatch"):
        FeatureDataset(
            dates=(date(2026, 3, 4),),
            feature_names=("f1",),
            feature_rows=((1.0,), (2.0,)),  # 2 rows != 1 date
            target_rates=(1.0,),
            source_currency="EUR",
            target_currency="USD",
        )

    # Non-finite feature value
    with pytest.raises(ValueError, match="Non-finite feature value"):
        FeatureDataset(
            dates=(date(2026, 3, 4),),
            feature_names=("f1",),
            feature_rows=((math.nan,),),
            target_rates=(1.0,),
            source_currency="EUR",
            target_currency="USD",
        )

    # Non-positive target rate
    with pytest.raises(ValueError, match="strictly positive"):
        FeatureDataset(
            dates=(date(2026, 3, 4),),
            feature_names=("f1",),
            feature_rows=((1.0,),),
            target_rates=(-1.0,),
            source_currency="EUR",
            target_currency="USD",
        )
