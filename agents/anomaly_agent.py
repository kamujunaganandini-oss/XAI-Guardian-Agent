"""Anomaly Detection Agent — runs CADEN anomaly detection pipeline."""
import pandas as pd
from caden.core.stage3_anomaly import detect_anomalies, compute_kpis
from caden.core.stage4_hypotheses import rank_hypotheses
from caden.core.stage5_charts import prepare_charts


class AnomalyDetectionAgent:
    name = "Anomaly Detection"

    def run(self, df: pd.DataFrame, semantic_model: dict) -> dict:
        logs = []
        logs.append(f"Running anomaly detection on {len(semantic_model['metrics'])} metrics")

        anomalies = detect_anomalies(df, semantic_model)
        for metric, info in anomalies.items():
            logs.append(f"metric '{metric}': {info['count']} anomalies detected")

        kpis = compute_kpis(df, semantic_model, anomalies)
        logs.append(f"KPIs → NCI={kpis['NCI']}%, DER={kpis['DER']}%, CDS={kpis['CDS']}%")

        hypotheses = rank_hypotheses(df, semantic_model, anomalies)
        logs.append(f"Ranked {len(hypotheses)} causal hypotheses")

        charts = prepare_charts(df, semantic_model, anomalies)
        logs.append(f"Prepared {len(charts)} chart(s) for display")

        return {
            "anomalies": anomalies,
            "kpis": kpis,
            "hypotheses": hypotheses,
            "charts": charts,
            "logs": logs,
        }
