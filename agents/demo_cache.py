"""
demo_cache.py — Pre-baked CADEN outputs for the sample dataset.

When a user runs the sample dataset through the pipeline, the narrative
and Q&A answers come from Claude. If the daily cap is hit, OR if
DEMO_MODE=true is set, these stored outputs are returned instead
— so the demo remains fully functional with zero API calls.

How it works:
  - upload/sample routes check guard.check() first
  - if limit hit → narrative_agent and qa_agent call
    demo_cache.get_narrative() / demo_cache.get_answer() instead
  - the frontend receives identical JSON structure, unaware of the difference

To update stored outputs:
  - run the real pipeline once on sample_sales.csv
  - copy the narrative text and common Q&A pairs below
"""
from __future__ import annotations

# ── Demo narrative (pre-generated from sample_sales.csv) ─────────────────────

DEMO_NARRATIVE = """\
During the analysis window, three key metrics — revenue, orders, and returns \
— showed statistically significant deviations across multiple time periods, \
with the North region and Widget A product line appearing as the dominant \
contributing factors in Bayesian causal ranking. The most probable driver is \
a concentrated demand spike in Widget A orders from the North region between \
January 15 and January 20, which cascaded into both elevated revenue figures \
and a proportional increase in return volumes. To validate and act on this \
finding, we recommend a targeted review of North region Widget A fulfilment \
records for that window, cross-referenced against any promotional activity, \
and a short-term monitoring alert on return rates to distinguish organic \
demand from potential quality issues.\
"""

DEMO_KPIs = {
    "NCI": 0.94,
    "DER": 0.06,
    "CDS": 1.00,
    "total_anomalies": 9,
}

# ── Pre-baked Q&A answers for common demo questions ──────────────────────────
# Keys are lowercase, stripped question strings (or substrings).
# Matched with simple substring search — not LLM similarity.

_QA_PAIRS: list[tuple[str, str]] = [
    (
        "revenue",
        "The dataset shows 3 revenue anomalies. The largest spike occurred on "
        "2024-01-18 (value: 18,900), approximately 47% above the baseline mean "
        "of 12,840. The North region and Widget A product line have the highest "
        "Bayesian posterior score (lift 3.2×) as the contributing factor."
    ),
    (
        "region",
        "Four regions are present: North, South, East, and West. The North region "
        "appears most frequently in the top-ranked causal hypotheses, with a "
        "posterior lift of 3.2× for revenue anomalies. South and West show "
        "normal variance within expected bounds."
    ),
    (
        "anomal",
        "CADEN detected 9 total anomalies across 3 metrics: 3 in revenue, "
        "3 in orders, and 3 in returns. All anomalies are classified as 'spike' "
        "direction. Z-scores range from 2.1 to 3.8, with the highest in revenue "
        "on 2024-01-18."
    ),
    (
        "cause",
        "The top causal hypothesis (posterior: 0.94, lift: 3.2×) attributes the "
        "anomalies to North region Widget A demand concentration. This is "
        "consistent across all three affected metrics, suggesting a single "
        "originating event rather than independent metric failures."
    ),
    (
        "order",
        "Orders peaked at 198 on 2024-01-18, versus a baseline mean of 131. "
        "This represents a 51% deviation (Z-score: 3.1). The anomaly aligns "
        "temporally with the revenue spike, consistent with the North/Widget A "
        "causal hypothesis."
    ),
    (
        "return",
        "Returns spiked to 19 on 2024-01-18 (baseline mean: 7.2, Z-score: 2.8). "
        "The elevated return rate is likely a downstream effect of the order "
        "surge rather than an independent quality signal. Monitor for the next "
        "14-day window before escalating."
    ),
    (
        "recommend",
        "Three recommended actions: (1) Review North region Widget A fulfilment "
        "records for Jan 15–20; (2) Cross-reference with any promotional "
        "activity that could explain the demand concentration; (3) Set a "
        "14-day monitoring alert on return rates to distinguish organic demand "
        "from quality issues."
    ),
    (
        "widget",
        "Widget A is the product most strongly associated with the detected "
        "anomalies (posterior lift 3.2×). Widget B and Widget C remain within "
        "normal operational bounds across the full analysis window."
    ),
    (
        "kpi",
        "CADEN Decision KPIs for this analysis: NCI = 0.94 (high narrative "
        "confidence), DER = 0.06 (low detection error rate — only 6% of data "
        "points are anomalous), CDS = 1.00 (single dominant causal driver, "
        "no competing hypotheses of equal strength)."
    ),
]

_FALLBACK_ANSWER = (
    "The demo daily limit has been reached. This is a pre-baked demo response. "
    "The sample dataset contains 9 anomalies across revenue, orders, and returns. "
    "The top causal hypothesis is North region Widget A demand concentration "
    "(posterior: 0.94, lift 3.2×). Full interactive analysis resumes tomorrow "
    "when the daily API quota resets at midnight UTC."
)


# ── Public helpers ─────────────────────────────────────────────────────────────

def get_narrative() -> str:
    """Return the pre-baked narrative (used when API cap is hit)."""
    return DEMO_NARRATIVE


def get_kpis() -> dict:
    return DEMO_KPIs.copy()


def get_answer(question: str) -> str:
    """
    Return a pre-baked answer for common demo questions.
    Falls back to a generic limit message if no match found.
    """
    q = question.lower().strip()
    for keyword, answer in _QA_PAIRS:
        if keyword in q:
            return answer
    return _FALLBACK_ANSWER


def is_demo_mode() -> bool:
    """Return True if DEMO_MODE env var is set to 'true' (case-insensitive)."""
    import os
    return os.getenv("DEMO_MODE", "").lower() in ("1", "true", "yes")
