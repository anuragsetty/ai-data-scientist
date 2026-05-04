from __future__ import annotations

from typing import Any


def evaluate_evidence_quality(metrics: dict[str, Any], explainability: dict[str, Any]) -> dict[str, Any]:
    all_metrics = metrics.get("all_metrics", {})
    best_model = metrics.get("best_model")
    top_features = explainability.get("permutation_importance", [])
    shap_meta = explainability.get("shap", {})

    checks = {
        "has_model_metrics": bool(all_metrics),
        "best_model_selected": bool(best_model),
        "has_feature_importance": bool(top_features),
        "shap_enabled": bool(shap_meta.get("enabled", False)),
    }
    confidence = sum(1 for value in checks.values() if value) / max(len(checks), 1)
    return {
        "checks": checks,
        "confidence_score": round(confidence, 2),
        "evidence_notes": [
            f"Compared {len(all_metrics)} baseline model(s).",
            f"Top importance features available: {min(len(top_features), 10)}.",
            f"Best model candidate: {best_model}.",
        ],
    }
