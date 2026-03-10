"""Data Understanding Agent — builds semantic model from uploaded CSV."""
import pandas as pd
from caden.core.stage1_ingestion import load_and_validate
from caden.core.stage2_discovery import discover_semantic_model


class DataUnderstandingAgent:
    name = "Data Understanding"

    def run(self, filepath: str) -> dict:
        logs = []
        logs.append(f"Loading dataset from {filepath}")

        df, report = load_and_validate(filepath)
        logs.append(f"Loaded {report['rows']} rows × {len(report['columns'])} columns")

        semantic_model = discover_semantic_model(df)
        logs.append(f"Detected time column: '{semantic_model['time_column']}'")
        logs.append(f"Detected metrics: {semantic_model['metrics']}")
        logs.append(f"Detected dimensions: {semantic_model['dimensions']}")

        return {
            "df": df,
            "report": report,
            "semantic_model": semantic_model,
            "logs": logs,
        }
