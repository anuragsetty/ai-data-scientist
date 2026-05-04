from __future__ import annotations

from typing import Any


def build_initial_thoughts(user_goal: str, target_column: str | None) -> list[str]:
    return [
        f"Primary objective: {user_goal}",
        f"Target column selected: {target_column or 'not provided'}",
        "Need to verify data quality before model training.",
        "Prefer interpretable baseline before optimization.",
    ]


def build_assumptions(dataset_summary: dict[str, Any], target_column: str | None) -> list[str]:
    rows = dataset_summary.get("rows", 0)
    cols = dataset_summary.get("cols", 0)
    assumptions = [
        f"Dataset has enough samples for a baseline split (rows={rows}).",
        f"Feature dimensionality is manageable (cols={cols}).",
        "Missing values can be handled with standard imputers.",
    ]
    if target_column:
        assumptions.append(f"Column '{target_column}' is the supervised prediction target.")
    return assumptions


def build_hypotheses(task_type: str | None, numeric_cols: list[str], categorical_cols: list[str]) -> list[str]:
    return [
        f"A tree-based model will provide robust baseline performance for {task_type or 'unknown'} tasks.",
        f"Numeric features ({len(numeric_cols)}) are likely predictive after scaling/imputation.",
        f"Categorical features ({len(categorical_cols)}) can add signal after one-hot encoding.",
    ]


def build_milestones() -> list[str]:
    return [
        "Validate user goal and target variable.",
        "Profile dataset and infer usable column types.",
        "Train baseline models and compare metrics.",
        "Validate evidence quality and critique outcomes.",
        "Deliver concise final summary and report artifacts.",
    ]
