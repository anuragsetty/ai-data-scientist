from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def _build_preprocessor(X: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    numeric_features = list(X.select_dtypes(include=["number"]).columns)
    categorical_features = [c for c in X.columns if c not in numeric_features]

    numeric_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )
    return preprocessor, numeric_features, categorical_features


def train_baseline_model(
    df: pd.DataFrame | None,
    target_column: str | None,
    task_type: str | None,
    plan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if df is None or not target_column:
        raise ValueError("Dataframe and target_column are required.")
    if target_column not in df.columns:
        raise ValueError(f"Missing target column: {target_column}")

    feature_columns = (plan or {}).get("feature_columns") or [c for c in df.columns if c != target_column]
    X = df[feature_columns].copy()
    y = df[target_column]

    preprocessor, _, _ = _build_preprocessor(X)
    inferred_task = task_type or "classification"

    if inferred_task == "classification":
        candidates = {
            "logistic_regression": LogisticRegression(max_iter=1000),
            "random_forest": RandomForestClassifier(random_state=42),
            "gradient_boosting": GradientBoostingClassifier(random_state=42),
        }
    else:
        candidates = {
            "linear_regression": LinearRegression(),
            "random_forest": RandomForestRegressor(random_state=42),
            "gradient_boosting": GradientBoostingRegressor(random_state=42),
        }

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    trained_models: dict[str, Pipeline] = {}
    for name, estimator in candidates.items():
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        trained_models[name] = pipeline

    # Keep the strongest tree-based model as the default explainable model.
    selected_model_name = "random_forest" if "random_forest" in trained_models else next(iter(trained_models))
    return {
        "task_type": inferred_task,
        "feature_columns": feature_columns,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "models": trained_models,
        "selected_model_name": selected_model_name,
        "selected_model": trained_models[selected_model_name],
    }
