"""Orchestrator — coordinates all CADEN agents + RAG memory."""
import pandas as pd
from agents.data_agent import DataUnderstandingAgent
from agents.anomaly_agent import AnomalyDetectionAgent
from agents.narrative_agent import NarrativeAgent
from agents.qa_agent import InsightQAAgent
from agents.vector_store import VectorStore


class CADENOrchestrator:
    def __init__(self):
        self.data_agent      = DataUnderstandingAgent()
        self.anomaly_agent   = AnomalyDetectionAgent()
        self.narrative_agent = NarrativeAgent()
        self.qa_agent        = InsightQAAgent()
        self.vector_store    = VectorStore()

        self.df: pd.DataFrame  = None
        self.semantic_model    = {}
        self.anomalies         = {}
        self.hypotheses        = []
        self.kpis              = {}
        self.charts            = []
        self.narrative         = ""
        self.chat_history      = []
        self.agent_logs        = []

    # ── PIPELINE ─────────────────────────────────────────────────────────────

    def run_pipeline(
        self,
        filepath: str,
        dataset_name: str = "dataset",
        uid: str = "",
        ip:  str = "",
    ) -> dict:
        self.agent_logs   = []
        self.chat_history = []
        self.vector_store.clear()

        # Stage 1+2: Data understanding
        data_result = self.data_agent.run(filepath)
        self._log_agent(self.data_agent.name, data_result["logs"])
        self.df             = data_result["df"]
        self.semantic_model = data_result["semantic_model"]

        # Stage 3+4+5: Anomaly detection
        anom_result = self.anomaly_agent.run(self.df, self.semantic_model)
        self._log_agent(self.anomaly_agent.name, anom_result["logs"])
        self.anomalies  = anom_result["anomalies"]
        self.kpis       = anom_result["kpis"]
        self.hypotheses = anom_result["hypotheses"]
        self.charts     = anom_result["charts"]

        # Narrative — passes uid/ip so the guard can evaluate
        narr_result = self.narrative_agent.run(
            self.semantic_model, self.anomalies,
            self.hypotheses, self.kpis, dataset_name,
            uid=uid, ip=ip,
        )
        self._log_agent(self.narrative_agent.name, narr_result["logs"])
        self.narrative = narr_result["narrative"]

        self._build_rag_memory()
        self._log_agent("RAG Memory", [f"Indexed {len(self.vector_store)} documents"])

        return self._build_pipeline_response(data_result["report"])

    # ── RAG INDEXING ─────────────────────────────────────────────────────────

    def _build_rag_memory(self):
        items = []
        for metric, info in self.anomalies.items():
            if info["count"] == 0:
                continue
            times      = info.get("anomaly_times", [])
            values     = info.get("anomaly_values", [])
            directions = info.get("anomaly_directions", [])
            mean       = info.get("mean", 0)
            std        = info.get("std", 0)
            events = [
                f"{metric} {d} to {v:.2f} on {t}"
                for t, v, d in zip(times, values, directions)
            ]
            text = (
                f"Anomaly detected in {metric}. {info['count']} anomalous events. "
                f"Baseline: mean={mean:.2f}, std={std:.2f}. "
                f"Events: {'; '.join(events[:5])}."
            )
            items.append((text, {"type": "anomaly", "metric": metric,
                                  "count": info["count"], "times": times[:5]}))
        for h in self.hypotheses:
            text = (
                f"Causal hypothesis: {h['description']}. "
                f"Lift: {h['lift']}x. Posterior: {h['posterior_score']}. "
                f"Metric: {h['metric']}. {h['dimension']}={h['value']}."
            )
            items.append((text, {"type": "hypothesis", **h}))
        if self.narrative and not self.narrative.startswith("System Status"):
            items.append((self.narrative, {"type": "narrative"}))
        kpi_text = (
            f"Decision KPIs: NCI={self.kpis.get('NCI',0)}%, "
            f"DER={self.kpis.get('DER',0)}%, CDS={self.kpis.get('CDS',0)}%. "
            f"Total anomalies: {self.kpis.get('total_anomalies',0)}."
        )
        items.append((kpi_text, {"type": "kpis"}))
        self.vector_store.add_many(items)

    # ── Q&A WITH RAG ─────────────────────────────────────────────────────────

    def answer_question(
        self,
        question: str,
        uid: str = "",
        ip:  str = "",
    ) -> dict:
        if self.df is None:
            return {"answer": "No dataset loaded. Please upload a CSV first.", "logs": []}

        hits = self.vector_store.search(question, k=4)
        rag_context = "\n".join(
            f"[{h['metadata'].get('type','context')}] {h['text']}"
            for h in hits if h["score"] > 0.05
        ) if hits else ""

        result = self.qa_agent.answer(
            question, self.df, self.semantic_model,
            self.chat_history, rag_context=rag_context,
            uid=uid, ip=ip,
        )
        self._log_agent(self.qa_agent.name, result["logs"])
        self.chat_history.append({"q": question, "a": result["answer"]})
        return result

    # ── HELPERS ──────────────────────────────────────────────────────────────

    def _log_agent(self, agent_name: str, logs: list):
        for log in logs:
            self.agent_logs.append({"agent": agent_name, "message": log})

    def _build_pipeline_response(self, report: dict) -> dict:
        return {
            "semantic_model": self.semantic_model,
            "report": report,
            "anomalies": self.anomalies,
            "kpis": self.kpis,
            "hypotheses": self.hypotheses,
            "charts": self.charts,
            "narrative": self.narrative,
            "agent_logs": self.agent_logs,
        }

    def get_presentation_data(self) -> dict:
        return {
            "semantic_model": self.semantic_model,
            "kpis": self.kpis,
            "anomalies": self.anomalies,
            "hypotheses": self.hypotheses,
            "narrative": self.narrative,
            "chat_history": self.chat_history,
            "charts": self.charts,
        }
