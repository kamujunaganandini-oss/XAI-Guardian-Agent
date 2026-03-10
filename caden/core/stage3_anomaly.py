"""Stage 3: Multivariate Anomaly Detection"""
import pandas as pd
import numpy as np
from typing import Optional


def detect_anomalies(df: pd.DataFrame, semantic_model: dict, z_threshold: float = 2.5) -> dict:
    """
    Governed multivariate anomaly detection using Z-score + IQR hybrid.
    Returns anomalies per metric with context.
    """
    results = {}
    metrics = semantic_model.get("metrics", [])
    time_col = semantic_model.get("time_column")

    for metric in metrics:
        if metric not in df.columns:
            continue
        series = df[metric].dropna()
        if len(series) < 5:
            continue

        mean = series.mean()
        std = series.std()
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1

        z_scores = (df[metric] - mean) / (std + 1e-9)
        iqr_outlier = (df[metric] < (q1 - 1.5 * iqr)) | (df[metric] > (q3 + 1.5 * iqr))
        z_outlier = z_scores.abs() > z_threshold

        anomaly_mask = z_outlier | iqr_outlier
        anomaly_rows = df[anomaly_mask].copy()
        anomaly_rows["_z_score"] = z_scores[anomaly_mask]
        anomaly_rows["_direction"] = anomaly_rows[metric].apply(
            lambda v: "spike" if v > mean else "drop"
        )

        if time_col and time_col in df.columns:
            time_info = anomaly_rows[time_col].astype(str).tolist()
        else:
            time_info = anomaly_rows.index.tolist()

        results[metric] = {
            "count": int(anomaly_mask.sum()),
            "mean": float(mean),
            "std": float(std),
            "anomaly_indices": anomaly_rows.index.tolist(),
            "anomaly_times": time_info,
            "anomaly_values": anomaly_rows[metric].tolist(),
            "anomaly_directions": anomaly_rows["_direction"].tolist(),
            "z_scores": anomaly_rows["_z_score"].round(3).tolist(),
        }

    return results


def compute_kpis(df: pd.DataFrame, semantic_model: dict, anomalies: dict) -> dict:
    """
    Compute decision confidence KPIs:
    NCI = Narrative Confidence Index
    DER = Detection Error Rate  
    CDS = Contextual Density Score
    """
    metrics = semantic_model.get("metrics", [])
    total_points = len(df) * max(len(metrics), 1)
    total_anomalies = sum(v["count"] for v in anomalies.values())

    nci = max(0, 1 - (total_anomalies / max(total_points, 1))) * 100
    der = (total_anomalies / max(total_points, 1)) * 100
    dims = len(semantic_model.get("dimensions", []))
    cds = min(100, (dims / max(len(metrics), 1)) * 50 + 50)

    return {
        "NCI": round(nci, 1),
        "DER": round(der, 2),
        "CDS": round(cds, 1),
        "total_anomalies": total_anomalies,
    }
