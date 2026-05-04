from __future__ import annotations

from typing import Any

import pandas as pd


def infer_column_types(df: pd.DataFrame | None) -> dict[str, Any]:
    if df is None:
        raise ValueError("Dataframe is required for column inference.")
    numeric = list(df.select_dtypes(include=["number"]).columns)
    bool_cols = list(df.select_dtypes(include=["bool"]).columns)
    datetime_cols = list(df.select_dtypes(include=["datetime64[ns]"]).columns)
    categorical = [c for c in df.columns if c not in set(numeric + bool_cols + datetime_cols)]
    return {
        "numeric": numeric,
        "categorical": categorical,
        "boolean": bool_cols,
        "datetime": datetime_cols,
    }


def infer_task_type(df: pd.DataFrame, target_column: str) -> str:
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found.")
    target = df[target_column]
    if pd.api.types.is_numeric_dtype(target):
        unique_count = target.nunique(dropna=True)
        if unique_count <= 10:
            return "classification"
        return "regression"
    return "classification"
