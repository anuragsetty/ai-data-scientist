from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.agent.graph import run_workflow
from src.agent.state import AgentState


def test_agent_flow_end_to_end(tmp_path: Path):
    df = pd.DataFrame(
        {
            "age": [25, 30, 35, 28, 40, 50, 29, 45, 32, 38],
            "income": [50, 60, 80, 55, 90, 110, 58, 100, 70, 85],
            "churn": [0, 0, 1, 0, 1, 1, 0, 1, 0, 1],
        }
    )
    csv_path = tmp_path / "sample.csv"
    df.to_csv(csv_path, index=False)

    state = AgentState(dataset_path=str(csv_path), target_column="churn", output_dir=str(tmp_path))
    result = run_workflow(state, prefer_langgraph=False)

    assert result.metrics["best_model"] in result.metrics["all_metrics"]
    assert "permutation_importance" in result.explainability
    assert Path(result.report["markdown_path"]).exists()
