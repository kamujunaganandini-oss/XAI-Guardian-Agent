"""
Narrative Agent — Stage 4 narrative generation.
Mirrors the original CADEN stage4.py (run_stage4_llm) logic exactly,
with api_guard protection wired in.
"""
import os
import anthropic
from agents.api_guard import guard
from agents.demo_cache import get_narrative as demo_narrative, is_demo_mode


class NarrativeAgent:
    name = "Narrative Generation"

    def run(
        self,
        semantic_model: dict,
        anomalies: dict,
        hypotheses: list,
        kpis: dict,
        dataset_name: str = "uploaded dataset",
        uid: str = "",
        ip:  str = "",
    ) -> dict:
        logs = []

        stage1_output = self._build_stage1(anomalies, kpis)
        stage2_output = self._build_stage2(anomalies, semantic_model)
        stage3_output = self._build_stage3(hypotheses)

        logs.append(f"decision_gate: {stage1_output['decision_gate']}")

        narrative = self._run_stage4_llm(
            stage1_output, stage2_output, stage3_output,
            uid=uid, ip=ip,
        )
        logs.append("Narrative generated")
        return {"narrative": narrative, "logs": logs}

    # ------------------------------------------------------------------ #
    #  Adapter                                                            #
    # ------------------------------------------------------------------ #

    def _build_stage1(self, anomalies, kpis):
        total = kpis.get("total_anomalies", 0)
        der   = kpis.get("DER", 0.0)
        if total == 0:
            return {"decision_gate": "stop",
                    "reason": "No significant anomalies were detected across any metric"}
        risk_score = min(der / 100.0, 1.0)
        level = "HIGH" if risk_score >= 0.15 else ("MEDIUM" if risk_score >= 0.05 else "LOW")
        all_times = []
        for info in anomalies.values():
            all_times.extend(info.get("anomaly_times", []))
        window_start = str(min(all_times)) if all_times else "N/A"
        window_end   = str(max(all_times)) if all_times else "N/A"
        return {"decision_gate": "proceed", "risk_score": risk_score,
                "anomaly_level": level, "window_start": window_start,
                "window_end": window_end}

    def _build_stage2(self, anomalies, semantic_model):
        signals = {}
        for metric, info in anomalies.items():
            if info["count"] == 0:
                continue
            directions  = info.get("anomaly_directions", [])
            dominant    = "spike" if directions.count("spike") >= directions.count("drop") else "drop"
            total_rows  = info.get("total_rows", 50)
            strength    = round(min(info["count"] / max(total_rows, 1) * 5, 1.0), 3)
            strength    = max(strength, 0.35)
            signals[metric] = {"direction": dominant, "strength": strength}
        return {"signals": signals}

    def _build_stage3(self, hypotheses):
        return [
            {"hypothesis": f"{h['dimension']}='{h['value']}' linked to {h['metric']} anomaly",
             "posterior": h.get("posterior_score", 0.5)}
            for h in hypotheses
        ]

    # ------------------------------------------------------------------ #
    #  LLM call with guard                                                #
    # ------------------------------------------------------------------ #

    def _run_stage4_llm(self, stage1_output, stage2_output, stage3_output,
                         uid: str = "", ip: str = ""):
        if stage1_output.get("decision_gate") == "stop":
            reason = stage1_output.get("reason", "No significant anomaly detected")
            return (
                "System Status Update:\n\n"
                "No significant anomalies were detected during the current monitoring window.\n"
                f"Reason: {reason}.\n"
                "The system remains within expected operational behavior. No action is required."
            )

        # ── Demo mode or daily cap check ──────────────────────────────────
        if is_demo_mode():
            return demo_narrative()

        allowed, reason = guard.check(uid=uid, ip=ip)
        if not allowed:
            return f"[API limit] {reason}\n\n" + demo_narrative()

        # ── Cache lookup ──────────────────────────────────────────────────
        top        = stage3_output[0] if stage3_output else {"hypothesis": "Unknown", "posterior": 0.0}
        metric_str = ", ".join(k for k, v in stage2_output["signals"].items() if v["strength"] > 0.3)
        cache_key  = guard.make_key(f"narrative|{metric_str}|{top['hypothesis']}")
        cached     = guard.get_cache(cache_key)
        if cached:
            return cached.get("text", "")

        # ── Build prompt (exact replica of original stage4.py) ────────────
        magnitude  = round(stage1_output["risk_score"] * 100, 1)
        date_range = f"{stage1_output['window_start']} to {stage1_output['window_end']}"
        evidence   = "; ".join(
            f"{k} {v['direction']}" for k, v in stage2_output["signals"].items()
            if v["strength"] > 0.3
        )
        prompt = f"""
    Anomaly detected: {metric_str} deviated during {date_range}.
    Severity level: {stage1_output['anomaly_level']} ({magnitude}% risk score).

    Most likely cause: {top['hypothesis']} ({top['posterior']:.0%} confidence)
    Supporting evidence: {evidence}

    Generate a 3-sentence executive summary that:
    1. States what happened
    2. Explains the probable cause
    3. Recommends an action

    Use direct, non-technical language suitable for senior leadership.
    """

        try:
            api_key = os.getenv("ANTHROPIC_API_KEY")
            if not api_key:
                raise RuntimeError("Anthropic API key not found")
            client   = anthropic.Anthropic(api_key=api_key)
            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=500,
                messages=[{"role": "user", "content": prompt}],
            )
            text = response.content[0].text.strip()
            guard.record_call()
            guard.set_cache(cache_key, {"text": text})
            return text

        except Exception as e:
            print(f"[NarrativeAgent] LLM exception: {type(e).__name__}: {e}")
            hypothesis_name = top.get("hypothesis", "Unknown")
            return (
                "An anomaly was detected, but an automated narrative could not be generated.\n"
                f"Top hypothesis: {hypothesis_name}\n"
                "Please refer to structured analysis and KPIs."
            )
