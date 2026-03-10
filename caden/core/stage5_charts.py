"""Stage 5: Chart Data Preparation for Plotly"""
import pandas as pd
import numpy as np
import json


def prepare_charts(df: pd.DataFrame, semantic_model: dict, anomalies: dict) -> list:
    """
    Prepare chart data payloads for Plotly rendering in the browser.
    Returns list of chart spec dicts.
    """
    charts = []
    time_col = semantic_model.get("time_column")
    metrics = semantic_model.get("metrics", [])
    dimensions = semantic_model.get("dimensions", [])

    # Time series charts for each metric
    if time_col and time_col in df.columns:
        try:
            df_sorted = df.copy()
            df_sorted[time_col] = pd.to_datetime(df_sorted[time_col], errors="coerce")
            df_sorted = df_sorted.sort_values(time_col)
            times = df_sorted[time_col].dt.strftime("%Y-%m-%d").tolist()
        except Exception:
            df_sorted = df
            times = df[time_col].astype(str).tolist()

        for metric in metrics[:4]:
            if metric not in df.columns:
                continue
            values = df_sorted[metric].tolist()
            anomaly_info = anomalies.get(metric, {})
            anom_idx = anomaly_info.get("anomaly_indices", [])

            anom_times = [times[i] for i in range(len(times)) if df_sorted.index[i] in anom_idx]
            anom_vals = [values[i] for i in range(len(values)) if df_sorted.index[i] in anom_idx]

            charts.append({
                "type": "timeseries",
                "title": f"{metric} Over Time",
                "metric": metric,
                "x": times,
                "y": values,
                "anomaly_x": anom_times,
                "anomaly_y": anom_vals,
            })

    # Bar chart: metric by top dimension
    if dimensions:
        top_dim = dimensions[0]
        for metric in metrics[:2]:
            if metric not in df.columns or top_dim not in df.columns:
                continue
            grouped = df.groupby(top_dim)[metric].mean().sort_values(ascending=False).head(10)
            charts.append({
                "type": "bar",
                "title": f"Avg {metric} by {top_dim}",
                "metric": metric,
                "dimension": top_dim,
                "x": grouped.index.astype(str).tolist(),
                "y": grouped.round(2).tolist(),
            })

    # Anomaly summary donut
    anom_counts = {m: v["count"] for m, v in anomalies.items() if v["count"] > 0}
    normal_counts = {m: len(df) - v["count"] for m, v in anomalies.items() if v["count"] > 0}
    if anom_counts:
        charts.append({
            "type": "donut",
            "title": "Anomaly Distribution",
            "labels": list(anom_counts.keys()),
            "values": list(anom_counts.values()),
        })

    return charts
