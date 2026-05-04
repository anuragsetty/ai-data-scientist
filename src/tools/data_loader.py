from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_csv(path: str | Path | None) -> pd.DataFrame:
    if not path:
        raise ValueError("A CSV path is required.")
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"CSV not found: {file_path}")
    return pd.read_csv(file_path)
