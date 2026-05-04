from __future__ import annotations

from typing import Any

from src.integrations.openai_client import OpenAIPlanner


def build_rule_based_plan(column_info: dict[str, Any], target_column: str) -> dict[str, Any]:
    numeric = [c for c in column_info.get("numeric", []) if c != target_column]
    categorical = [c for c in column_info.get("categorical", []) if c != target_column]
    return {
        "feature_columns": numeric + categorical,
        "preprocessing_notes": [
            "Impute missing values",
            "Scale numeric features",
            "One-hot encode categorical features",
        ],
        "model_candidates": ["logistic_regression", "random_forest", "gradient_boosting"],
        "evaluation_focus": ["cross-validation", "holdout split"],
    }


def plan_analysis(
    profile: dict[str, Any],
    column_info: dict[str, Any],
    target_column: str,
) -> dict[str, Any]:
    planner = OpenAIPlanner.from_env()
    if planner is None:
        return build_rule_based_plan(column_info, target_column)
    prompt_payload = {
        "target_column": target_column,
        "profile": profile,
        "column_info": column_info,
    }
    llm_plan = planner.safe_plan(prompt_payload)
    return llm_plan or build_rule_based_plan(column_info, target_column)
