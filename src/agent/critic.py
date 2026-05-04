from __future__ import annotations

from typing import Any


def critique_analysis(
    assumptions: list[str],
    hypotheses: list[str],
    evidence: dict[str, Any],
    metrics: dict[str, Any],
) -> dict[str, Any]:
    confidence = float(evidence.get("confidence_score", 0.0))
    all_metrics = metrics.get("all_metrics", {})
    risk_flags: list[str] = []

    if len(all_metrics) < 2:
        risk_flags.append("Few models compared; ranking may be unstable.")
    if confidence < 0.75:
        risk_flags.append("Evidence confidence is moderate/low; validate with additional tests.")
    if not evidence.get("checks", {}).get("has_feature_importance"):
        risk_flags.append("No feature importance found; interpretability is limited.")

    return {
        "assumptions_reviewed": assumptions,
        "hypotheses_reviewed": hypotheses,
        "strengths": [
            "Deterministic end-to-end baseline workflow completed.",
            "Model evaluation and explainability artifacts were generated.",
        ],
        "risk_flags": risk_flags,
        "recommendations": [
            "Run cross-validation and compare to holdout metrics.",
            "Assess data leakage and feature drift risks.",
            "Iterate on feature engineering after baseline review.",
        ],
    }
