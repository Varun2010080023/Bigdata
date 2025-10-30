from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error

from models.features import TARGET_COLUMN


@dataclass
class NowcastResult:
    model_name: str
    metrics: Dict[str, float]
    predictions: pd.Series
    target: pd.Series


def _split_features(
    df: pd.DataFrame, feature_columns: Iterable[str], target_column: str = TARGET_COLUMN
) -> Tuple[pd.DataFrame, pd.Series]:
    missing = [col for col in feature_columns if col not in df.columns]
    if missing:
        raise KeyError(f"Missing feature columns: {missing}")
    if target_column not in df.columns:
        raise KeyError(f"Target column '{target_column}' not found in dataframe.")
    X = df[feature_columns]
    y = df[target_column]
    return X, y


def _evaluate(y_true: pd.Series, y_pred: pd.Series) -> Dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_true, y_pred)),
    }


class BaselinePersistenceModel:
    """
    Predicts the current week ILI percentage by carrying forward the previous observation.
    """

    name = "baseline_persistence"

    def predict(self, df: pd.DataFrame, target_column: str = TARGET_COLUMN) -> pd.Series:
        if target_column not in df.columns:
            raise KeyError(f"Target column '{target_column}' missing from dataframe.")
        return df[target_column].shift(1).dropna()


def train_ridge_nowcast(
    df: pd.DataFrame,
    feature_columns: List[str],
    alpha: float = 1.0,
    target_column: str = TARGET_COLUMN,
) -> NowcastResult:
    X, y = _split_features(df, feature_columns, target_column)
    model = Ridge(alpha=alpha)
    model.fit(X, y)
    predictions = pd.Series(model.predict(X), index=df.index, name="ridge_prediction")
    metrics = _evaluate(y, predictions)
    return NowcastResult("ridge", metrics, predictions, y)


def train_random_forest_nowcast(
    df: pd.DataFrame,
    feature_columns: List[str],
    target_column: str = TARGET_COLUMN,
    n_estimators: int = 300,
    max_depth: int | None = 8,
    random_state: int = 42,
) -> NowcastResult:
    X, y = _split_features(df, feature_columns, target_column)
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
    )
    model.fit(X, y)
    predictions = pd.Series(model.predict(X), index=df.index, name="rf_prediction")
    metrics = _evaluate(y, predictions)
    return NowcastResult("random_forest", metrics, predictions, y)
