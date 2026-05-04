from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class AgentState:
    user_goal: str = "Build a reliable baseline model and explain results."
    dataset_path: str | None = None
    target_column: str | None = None
    task_type: str | None = None
    output_dir: str = "reports"

    dataset_summary: dict[str, Any] = field(default_factory=dict)
    assumptions: list[str] = field(default_factory=list)
    hypotheses: list[str] = field(default_factory=list)
    df: pd.DataFrame | None = None
    thoughts: list[str] = field(default_factory=list)
    profile: dict[str, Any] = field(default_factory=dict)
    column_info: dict[str, Any] = field(default_factory=dict)
    plan: dict[str, Any] = field(default_factory=dict)
    milestones: list[str] = field(default_factory=list)
    actions_taken: list[str] = field(default_factory=list)
    action_timeline: list[dict[str, str]] = field(default_factory=list)
    model_bundle: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    explainability: dict[str, Any] = field(default_factory=dict)
    evidence: dict[str, Any] = field(default_factory=dict)
    critique: dict[str, Any] = field(default_factory=dict)
    final_summary: str = ""
    report: dict[str, str] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def ensure_output_dir(self) -> Path:
        path = Path(self.output_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def log_action(self, step: str, note: str = "") -> None:
        self.actions_taken.append(step)
        self.action_timeline.append(
            {
                "step": step,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "note": note,
            }
        )
