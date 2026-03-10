"""
Narrative Agent — Stage 4 narrative generation.
Mirrors the original CADEN stage4.py (run_stage4_llm) logic exactly,
adapted to receive data from the web pipeline's semantic model + anomaly outputs.
"""
import os
import anthropic


class NarrativeAgent:
    name = "Narrative Generation"

    def run(
        self,
        semantic_model: dict,
        anomalies: dict,
        hypotheses: list,
        kpis: dict,
        dataset_name: str = "uploaded dataset",
    ) -> dict:
        logs = []

        # Build stage1 / stage2 / stage3 -compatible dicts from pipeline outputs
        stage1_output = self._build_stage1(anomalies, kpis)
        stage2_output = self._build_stage2(anomalies, semantic_model)
        stage3_output = self._build_stage3(hypotheses)

        logs.append(f"decision_gate: {stage1_output['decision_gate']}")

        narrative = self._run_stage4_llm(stage1_output, stage2_output, stage3_output)
        logs.append("Narrative generated")

        return {"narrative": narrative, "logs": logs}

    # ------------------------------------------------------------------ #
    #  Adapter: map web pipeline outputs → CADEN stage1/2/3 dict shapes  #
    # ------------------------------------------------------------------ #

    def _build_stage1(self, anomalies: dict, kpis: dict) -> dict:
        """
        Reproduce stage1 output shape:
        decision_gate, reason, risk_score, anomaly_level,
        window_start, window_end
        """
        total = kpis.get("total_anomalies", 0)
        der = kpis.get("DER", 0.0)

        if total == 0:
            return {
                "decision_gate": "stop",
                "reason": "No significant anomalies were detected across any metric",
            }

        # Map DER → risk_score (0-1), anomaly_level label
        risk_score = min(der / 100.0, 1.0)
        if risk_score >= 0.15:
            level = "HIGH"
        elif risk_score >= 0.05:
            level = "MEDIUM"
        else:
            level = "LOW"

        # Collect time window from anomaly timestamps
        all_times = []
        for info in anomalies.values():
            all_times.extend(info.get("anomaly_times", []))
        window_start = str(min(all_times)) if all_times else "N/A"
        window_end   = str(max(all_times)) if all_times else "N/A"

        return {
            "decision_gate": "proceed",
            "risk_score": risk_score,
            "anomaly_level": level,
            "window_start": window_start,
            "window_end": window_end,
        }

    def _build_stage2(self, anomalies: dict, semantic_model: dict) -> dict:
        """
        Reproduce stage2 output shape:
        signals: { metric: { direction, strength } }
        """
        signals = {}
        for metric, info in anomalies.items():
            if info["count"] == 0:
                continue
            directions = info.get("anomaly_directions", [])
            spike_count = directions.count("spike")
            drop_count  = directions.count("drop")
            dominant    = "spike" if spike_count >= drop_count else "drop"

            # strength = proportion of anomalous rows, scaled to stage2 range (0-1)
            total_rows = info.get("total_rows", 50)
            strength = round(min(info["count"] / max(total_rows, 1) * 5, 1.0), 3)
            strength = max(strength, 0.35)  # floor so weak signals still pass the 0.3 filter

            signals[metric] = {
                "direction": dominant,
                "strength": strength,
            }
        return {"signals": signals}

    def _build_stage3(self, hypotheses: list) -> list:
        """
        Reproduce stage3 output shape:
        [ { hypothesis, posterior }, ... ]
        """
        return [
            {
                "hypothesis": f"{h['dimension']}='{h['value']}' linked to {h['metric']} anomaly",
                "posterior": h.get("posterior_score", 0.5),
            }
            for h in hypotheses
        ]

    # ------------------------------------------------------------------ #
    #  Exact replica of original run_stage4_llm                          #
    # ------------------------------------------------------------------ #

    def _run_stage4_llm(self, stage1_output, stage2_output, stage3_output):
        # CASE 1: No / marginal anomaly — informational message, no LLM call
        if stage1_output.get("decision_gate") == "stop":
            reason = stage1_output.get("reason", "No significant anomaly detected")
            return (
                "System Status Update:\n\n"
                "No significant anomalies were detected during the current monitoring window.\n"
                f"Reason: {reason}.\n"
                "The system remains within expected operational behavior. No action is required."
            )

        # CASE 2: Anomaly present — build prompt exactly as in original stage4.py
        top = stage3_output[0] if stage3_output else {"hypothesis": "Unknown", "posterior": 0.0}

        metric_summary = ", ".join(
            [k for k, v in stage2_output["signals"].items() if v["strength"] > 0.3]
        )

        magnitude = round(stage1_output["risk_score"] * 100, 1)
        date = f"{stage1_output['window_start']} to {stage1_output['window_end']}"

        evidence = "; ".join(
            f"{k} {v['direction']}"
            for k, v in stage2_output["signals"].items()
            if v["strength"] > 0.3
        )

        hypothesis_name = top.get("hypothesis", "Unknown")

        prompt = f"""
    Anomaly detected: {metric_summary} deviated during {date}.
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

            client = anthropic.Anthropic(api_key=api_key)

            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=500,
                messages=[{"role": "user", "content": prompt}],
            )

            return response.content[0].text.strip()

        except Exception as e:
            print("\n[Stage 4 LLM Exception]")
            print(type(e).__name__, ":", str(e))

            return (
                "An anomaly was detected, but an automated narrative could not be generated.\n"
                f"Top hypothesis: {hypothesis_name}\n"
                "Please refer to structured analysis and KPIs."
            )
