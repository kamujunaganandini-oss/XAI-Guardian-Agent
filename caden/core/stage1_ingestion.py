"""Stage 1: Data Ingestion & Validation"""
import pandas as pd
import numpy as np
from typing import Tuple


def load_and_validate(filepath: str) -> Tuple[pd.DataFrame, dict]:
    """Load CSV and perform basic validation."""
    df = pd.read_csv(filepath)
    report = {
        "rows": len(df),
        "columns": list(df.columns),
        "nulls": df.isnull().sum().to_dict(),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
    }
    return df, report
