"""Stage 4: Bayesian Causal Hypothesis Ranking"""
import pandas as pd
import numpy as np
from typing import Optional


def rank_hypotheses(df: pd.DataFrame, semantic_model: dict, anomalies: dict) -> list:
    """
    Correlate anomalous metrics with dimensions to surface causal hypotheses.
    Returns ranked list of hypotheses with posterior scores.
    """
    hypotheses = []
    metrics = semantic_model.get("metrics", [])
    dimensions = semantic_model.get("dimensions", [])

    for metric, anomaly_info in anomalies.items():
        if anomaly_info["count"] == 0:
            continue

        anomaly_idx = anomaly_info["anomaly_indices"]
        normal_idx = [i for i in df.index if i not in anomaly_idx]

        for dim in dimensions:
            if dim not in df.columns:
                continue
            try:
                anom_dist = df.loc[anomaly_idx, dim].value_counts(normalize=True)
                norm_dist = df.loc[normal_idx, dim].value_counts(normalize=True) if normal_idx else pd.Series()

                for val, anom_freq in anom_dist.items():
                    norm_freq = norm_dist.get(val, 0.01)
                    lift = anom_freq / norm_freq
                    if lift > 1.3:
                        hypotheses.append({
                            "metric": metric,
                            "dimension": dim,
                            "value": str(val),
                            "lift": round(float(lift), 2),
                            "anomaly_frequency": round(float(anom_freq), 3),
                            "posterior_score": round(min(float(lift) / 5.0, 1.0), 3),
                            "description": (
                                f"{dim}='{val}' appears {lift:.1f}x more often during "
                                f"{metric} anomalies vs normal periods"
                            ),
                        })
            except Exception:
                continue

    hypotheses.sort(key=lambda h: h["lift"], reverse=True)
    return hypotheses[:10]
