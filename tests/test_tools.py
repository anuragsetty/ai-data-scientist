from __future__ import annotations

import pandas as pd

from src.tools.column_inference import infer_column_types, infer_task_type
from src.tools.eda import profile_dataframe


def test_profile_dataframe():
    df = pd.DataFrame({"x": [1, 2, 3], "y": ["a", "b", "a"]})
    profile = profile_dataframe(df)
    assert profile["shape"]["rows"] == 3
    assert profile["shape"]["cols"] == 2


def test_column_inference_and_task_type():
    df = pd.DataFrame({"f1": [1, 2, 3, 4], "target": [0, 1, 0, 1]})
    info = infer_column_types(df)
    assert "f1" in info["numeric"]
    assert infer_task_type(df, "target") == "classification"
