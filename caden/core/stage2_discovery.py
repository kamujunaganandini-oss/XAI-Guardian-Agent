"""Stage 2: Dynamic Feature Discovery & Semantic Model"""
import pandas as pd
import numpy as np
from typing import Optional


def discover_semantic_model(df: pd.DataFrame) -> dict:
    """
    Automatically infer semantic model from dataset.
    Returns: {metrics, dimensions, time_column}
    """
    metrics = []
    dimensions = []
    time_column = None

    TIME_NAME_HINTS = {"date", "time", "datetime", "timestamp", "day", "week", "month", "year", "created_at", "updated_at"}

    # Collect string/object columns (compatible with pandas 2+3)
    str_cols = [c for c in df.columns if str(df[c].dtype) in ("object", "string", "str")]

    # First pass: name-hinted columns
    for col in str_cols:
        if col.lower() in TIME_NAME_HINTS or any(h in col.lower() for h in TIME_NAME_HINTS):
            try:
                parsed = pd.to_datetime(df[col], errors="coerce")
                if parsed.notna().mean() > 0.8:
                    time_column = col
                    break
            except Exception:
                pass

    # Second pass: any parseable column
    if time_column is None:
        for col in str_cols:
            try:
                parsed = pd.to_datetime(df[col], errors="coerce")
                if parsed.notna().mean() > 0.8:
                    time_column = col
                    break
            except Exception:
                pass

    for col in df.columns:
        # Skip already-identified time column
        if col == time_column:
            continue
        # Detect datetime64 columns
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            if time_column is None:
                time_column = col
            continue
        # Numeric → metric
        if pd.api.types.is_numeric_dtype(df[col]):
            metrics.append(col)
        # Categorical / object → dimension
        else:
            dimensions.append(col)

    return {
        "metrics": metrics,
        "dimensions": dimensions,
        "time_column": time_column,
    }


def _is_datetime(series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if series.dtype == object:
        try:
            parsed = pd.to_datetime(series, infer_datetime_format=True, errors="coerce")
            return parsed.notna().mean() > 0.8
        except Exception:
            return False
    return False
