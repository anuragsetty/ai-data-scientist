from __future__ import annotations

from pathlib import Path
from typing import Any


def _to_markdown(
    target_column: str,
    task_type: str,
    user_goal: str,
    profile: dict[str, Any],
    column_info: dict[str, Any],
    plan: dict[str, Any],
    metrics: dict[str, Any],
    explainability: dict[str, Any],
    scaffold: dict[str, Any] | None = None,
) -> str:
    scaffold = scaffold or {}
    return f"""# AI Data Scientist Report

## Overview
- User goal: `{user_goal}`
- Target column: `{target_column}`
- Task type: `{task_type}`
- Dataset shape: `{profile.get("shape", {})}`

## Cognitive Scaffold
- Thoughts: `{scaffold.get("thoughts", [])}`
- Assumptions: `{scaffold.get("assumptions", [])}`
- Hypotheses: `{scaffold.get("hypotheses", [])}`
- Milestones: `{scaffold.get("milestones", [])}`
- Actions taken: `{scaffold.get("actions_taken", [])}`
- Evidence: `{scaffold.get("evidence", {})}`
- Critique: `{scaffold.get("critique", {})}`
- Final summary: `{scaffold.get("final_summary", "")}`

## Column Inference
- Numeric: {column_info.get("numeric", [])}
- Categorical: {column_info.get("categorical", [])}
- Boolean: {column_info.get("boolean", [])}
- Datetime: {column_info.get("datetime", [])}

## Plan
- Features: {plan.get("feature_columns", [])}
- Notes: {plan.get("preprocessing_notes", [])}
- Candidates: {plan.get("model_candidates", [])}

## Evaluation
- Best model: `{metrics.get("best_model")}`
- Metrics: `{metrics.get("all_metrics")}`

## Explainability
- Permutation importance (top): `{explainability.get("permutation_importance", [])[:10]}`
- SHAP: `{explainability.get("shap")}`
"""


def generate_report(
    output_dir: Path,
    profile: dict[str, Any],
    column_info: dict[str, Any],
    plan: dict[str, Any],
    metrics: dict[str, Any],
    explainability: dict[str, Any],
    target_column: str,
    task_type: str,
    user_goal: str = "",
    scaffold: dict[str, Any] | None = None,
) -> dict[str, str]:
    md_content = _to_markdown(
        target_column,
        task_type,
        user_goal,
        profile,
        column_info,
        plan,
        metrics,
        explainability,
        scaffold,
    )
    html_content = "<html><body><pre>" + md_content.replace("<", "&lt;").replace(">", "&gt;") + "</pre></body></html>"

    md_path = output_dir / "report.md"
    html_path = output_dir / "report.html"
    md_path.write_text(md_content, encoding="utf-8")
    html_path.write_text(html_content, encoding="utf-8")
    return {"markdown_path": str(md_path), "html_path": str(html_path)}
