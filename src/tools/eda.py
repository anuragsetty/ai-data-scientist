from __future__ import annotations

from typing import Any

import pandas as pd


def profile_dataframe(df: pd.DataFrame | None) -> dict[str, Any]:
    if df is None:
        raise ValueError("Dataframe is required for profiling.")
    return {
        "shape": {"rows": int(df.shape[0]), "cols": int(df.shape[1])},
        "dtypes": {k: str(v) for k, v in df.dtypes.to_dict().items()},
        "missing": df.isna().sum().to_dict(),
        "numeric_summary": df.select_dtypes(include=["number"]).describe().to_dict(),
        "preview": df.head(5).to_dict(orient="records"),
    }
