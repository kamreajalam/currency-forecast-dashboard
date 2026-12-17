"""Supervised Machine Learning Forecasting Models.

Provides scikit-learn-based linear and regularized ridge regression forecasters
trained strictly on engineered time-series feature datasets.
"""

from __future__ import annotations

import math
from abc import abstractmethod
from collections.abc import Sequence
from typing import Any, Self

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler

from src.ml.dataset import InsufficientDataError, TimeSeriesDataset
from src.ml.features import FeatureDataset
from src.ml.models import (
    BaseForecaster,
    InvalidHorizonError,
    ModelError,
    ModelNotFittedError,
)

# ---------------------------------------------------------------------------
# Base Supervised Regression Forecaster
# ---------------------------------------------------------------------------


class BaseRegressionForecaster(BaseForecaster):
    """Abstract base class for scikit-learn supervised regression forecasting models."""

    def __init__(self) -> None:
        """Initialize unfitted regression forecaster."""
        self._scaler: StandardScaler | None = None
        self._is_fitted: bool = False
        self._feature_names: tuple[str, ...] | None = None
        self._last_train_row: tuple[float, ...] | None = None

    @property
    def is_fitted(self) -> bool:
        """Return True if model and scaler parameters have been fitted."""
        return self._is_fitted

    @property
    def scaler(self) -> StandardScaler | None:
        """Return the fitted StandardScaler instance, or None if unfitted."""
        return self._scaler

    @property
    def feature_names(self) -> tuple[str, ...] | None:
        """Return feature names learned during fitting, or None if unfitted."""
        return self._feature_names

    @property
    @abstractmethod
    def estimator(self) -> Any:
        """Return the underlying scikit-learn estimator instance."""

    @property
    def coef_(self) -> tuple[float, ...]:
        """Return the estimated feature coefficients.

        Raises:
            ModelNotFittedError: If model is unfitted.
        """
        if not self._is_fitted:
            raise ModelNotFittedError(f"{self.name} has not been fitted.")
        return tuple(float(c) for c in self.estimator.coef_)

    @property
    def intercept_(self) -> float:
        """Return the estimated intercept.

        Raises:
            ModelNotFittedError: If model is unfitted.
        """
        if not self._is_fitted:
            raise ModelNotFittedError(f"{self.name} has not been fitted.")
        return float(self.estimator.intercept_)

    def fit(self, dataset: FeatureDataset) -> Self:
        """Fit feature scaler and regression estimator on training data.

        Guarantees:
            - The scaler is fitted exclusively on training feature rows.
            - Model parameters are estimated solely from training targets.

        Args:
            dataset: FeatureDataset containing training features and targets.

        Returns:
            The fitted forecaster instance (self).

        Raises:
            TypeError: If dataset is not a FeatureDataset.
            InsufficientDataError: If dataset contains zero samples.
            ValueError: If features or targets contain malformed or non-finite values.
        """
        if isinstance(dataset, TimeSeriesDataset):
            raise TypeError(
                "Expected FeatureDataset for supervised regression, got TimeSeriesDataset. "
                "Please transform the dataset using build_feature_dataset() before calling fit()."
            )

        if not isinstance(dataset, FeatureDataset):
            raise TypeError(f"Expected FeatureDataset, got {type(dataset).__name__}.")

        if len(dataset) == 0:
            raise InsufficientDataError(
                f"Cannot fit {self.name} on an empty FeatureDataset."
            )

        X = dataset.feature_rows
        y = dataset.target_rates

        self._feature_names = dataset.feature_names
        self._last_train_row = X[-1]

        # Fit feature scaler strictly on training features
        self._scaler = StandardScaler()
        try:
            X_scaled = self._scaler.fit_transform(X)
            self.estimator.fit(X_scaled, y)
        except Exception as exc:
            self._is_fitted = False
            raise ModelError(f"Scikit-learn fitting failed: {exc}") from exc

        self._is_fitted = True
        return self

    def predict(
        self,
        features: FeatureDataset | Sequence[Sequence[float]] | Sequence[float] | None = None,
        horizon: int = 1,
    ) -> tuple[float, ...]:
        """Generate forecasts using the fitted model and scaler.

        Prediction modes:
            1. Explicit Features: Pass a FeatureDataset or sequence of feature rows.
               Generates a 1-step prediction for each provided feature row.
            2. Autonomous Fallback (features=None, horizon=1):
               Uses the final training feature row (dataset.feature_rows[-1]).
               Important distinction: This produces a prediction associated with that final
               training feature row (an in-sample projection of the final training target),
               not automatically the next unseen observation.
               Predicting the next unseen observation requires explicitly supplying the
               correctly constructed next-step feature row (derived from the latest observations).

        Args:
            features: Optional FeatureDataset or feature row(s) to predict from.
            horizon: Forecast horizon (must be 1 for one-step prediction).

        Returns:
            Tuple of finite predicted exchange rates.

        Raises:
            ModelNotFittedError: If predict() is called before fit().
            InvalidHorizonError: If horizon is not 1.
            TypeError: If features contains invalid types or formats.
            ValueError: If feature dimensionality or values are malformed.
        """
        if not self._is_fitted or self._scaler is None or self._last_train_row is None:
            raise ModelNotFittedError(
                f"{self.name} has not been fitted. Call fit() with training data first."
            )

        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
            raise InvalidHorizonError(
                f"Forecast horizon must be a positive integer >= 1, got {horizon!r}."
            )

        if horizon > 1:
            raise InvalidHorizonError(
                f"Multi-step forecasting (horizon={horizon}) without recursive feature generation "
                f"is not supported for {self.name}. Use horizon=1 or provide explicit feature rows."
            )

        expected_dim = len(self._feature_names) if self._feature_names else len(self._last_train_row)

        # Normalize feature input into a 2D sequence: list of rows
        if features is None:
            X_input: list[Sequence[float]] = [self._last_train_row]
        elif isinstance(features, FeatureDataset):
            if len(features) == 0:
                raise ValueError("FeatureDataset input cannot be empty.")
            X_input = list(features.feature_rows)
        elif isinstance(features, (list, tuple)):
            if len(features) == 0:
                raise ValueError("Features sequence cannot be empty.")
            first = features[0]
            if isinstance(first, bool):
                raise TypeError("Feature values must be numeric float or int, got bool.")
            if isinstance(first, (int, float)):
                # 1D single feature vector
                X_input = [features]  # type: ignore[list-item]
            elif isinstance(first, (list, tuple)):
                # 2D list of feature vectors
                X_input = list(features)  # type: ignore[arg-type]
            else:
                raise TypeError(
                    f"Invalid feature element type: {type(first).__name__}."
                )
        else:
            raise TypeError(
                f"Expected FeatureDataset or sequence of feature rows, got {type(features).__name__}."
            )

        # Validate feature dimensionality and finite numeric values
        validated_rows: list[list[float]] = []
        for r_idx, row in enumerate(X_input):
            if len(row) != expected_dim:
                raise ValueError(
                    f"Feature dimension mismatch at sample {r_idx}: expected {expected_dim} features, "
                    f"got {len(row)}."
                )
            row_floats: list[float] = []
            for c_idx, val in enumerate(row):
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise TypeError(
                        f"Feature value must be numeric float or int, got {val!r} at sample {r_idx}, feature {c_idx}."
                    )
                flt_val = float(val)
                if not math.isfinite(flt_val):
                    raise ValueError(
                        f"Non-finite feature value at sample {r_idx}, feature {c_idx}: {val}."
                    )
                row_floats.append(flt_val)
            validated_rows.append(row_floats)

        # Transform features using training-fitted scaler only (NEVER fit_transform)
        try:
            X_scaled = self._scaler.transform(validated_rows)
            raw_predictions = self.estimator.predict(X_scaled)
        except Exception as exc:
            raise ModelError(f"Scikit-learn prediction failed: {exc}") from exc

        # Ensure all predictions are finite
        predictions: list[float] = []
        for idx, pred in enumerate(raw_predictions):
            flt_pred = float(pred)
            if not math.isfinite(flt_pred):
                raise ValueError(
                    f"Model generated non-finite prediction at sample {idx}: {pred}."
                )
            predictions.append(flt_pred)

        return tuple(predictions)


# ---------------------------------------------------------------------------
# Concrete Supervised Forecasters
# ---------------------------------------------------------------------------


class LinearRegressionForecaster(BaseRegressionForecaster):
    """Supervised Linear Regression forecaster with standard feature scaling."""

    def __init__(self) -> None:
        """Initialize LinearRegressionForecaster."""
        super().__init__()
        self._estimator = LinearRegression()

    @property
    def name(self) -> str:
        """Return model identifier."""
        return "LinearRegressionForecaster"

    @property
    def estimator(self) -> LinearRegression:
        """Return the underlying LinearRegression estimator."""
        return self._estimator


class RidgeRegressionForecaster(BaseRegressionForecaster):
    """Supervised Ridge (L2 regularized) Regression forecaster with standard feature scaling."""

    def __init__(self, alpha: float = 1.0) -> None:
        """Initialize RidgeRegressionForecaster with configurable regularization strength.

        Args:
            alpha: L2 regularization strength (must be a finite positive number).

        Raises:
            ValueError: If alpha is non-numeric, boolean, non-finite, or <= 0.
        """
        super().__init__()
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
            raise TypeError(
                f"Ridge alpha must be a finite positive number, got {type(alpha).__name__}."
            )
        flt_alpha = float(alpha)
        if not math.isfinite(flt_alpha) or flt_alpha <= 0.0:
            raise ValueError(
                f"Ridge alpha must be a finite positive number, got {alpha}."
            )

        self._alpha = flt_alpha
        self._estimator = Ridge(alpha=self._alpha)

    @property
    def name(self) -> str:
        """Return model identifier."""
        return "RidgeRegressionForecaster"

    @property
    def alpha(self) -> float:
        """Return the regularization parameter alpha."""
        return self._alpha

    @property
    def estimator(self) -> Ridge:
        """Return the underlying Ridge estimator."""
        return self._estimator
