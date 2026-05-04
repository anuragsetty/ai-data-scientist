from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.agent.graph import run_workflow
from src.agent.state import AgentState

load_dotenv()

WORKFLOW_STEPS = [
    "understand_task",
    "inspect_data",
    "form_hypotheses",
    "plan_analysis",
    "execute_tools",
    "evaluate_evidence",
    "critique_result",
    "generate_report",
]

st.set_page_config(page_title="AI Data Scientist", layout="wide")
st.title("AI Data Scientist")
st.caption("Upload CSV -> select target -> baseline ML pipeline -> report")

uploaded_file = st.file_uploader("Upload CSV dataset", type=["csv"])

if uploaded_file is not None:
    df_preview = pd.read_csv(uploaded_file)
    st.subheader("Dataset Preview")
    st.dataframe(df_preview.head(20))

    user_goal = st.text_input(
        "Analysis goal",
        value="Build a reliable baseline model and explain key drivers.",
    )
    target = st.selectbox("Select target column", options=list(df_preview.columns))
    prefer_langgraph = st.checkbox("Use LangGraph when available", value=True)

    if st.button("Run Analysis", type="primary"):
        with st.spinner("Running workflow..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name

            state = AgentState(
                user_goal=user_goal,
                dataset_path=tmp_path,
                target_column=target,
                output_dir="reports",
            )
            state = run_workflow(state, prefer_langgraph=prefer_langgraph)

        st.success("Workflow complete.")
        st.subheader("Task Type")
        st.write(state.task_type)

        st.subheader("Cognitive Summary")
        st.write(state.final_summary)

        st.subheader("Scaffold Timeline")
        timeline_df = pd.DataFrame(state.action_timeline)
        completed = set(state.actions_taken)
        status_rows = [
            {"step": step, "status": "completed" if step in completed else "pending"}
            for step in WORKFLOW_STEPS
        ]
        status_df = pd.DataFrame(status_rows)
        st.dataframe(status_df, use_container_width=True)
        if not timeline_df.empty:
            st.dataframe(timeline_df, use_container_width=True)

        st.json(
            {
                "thoughts": state.thoughts,
                "assumptions": state.assumptions,
                "hypotheses": state.hypotheses,
                "milestones": state.milestones,
                "actions_taken": state.actions_taken,
                "action_timeline": state.action_timeline,
                "evidence": state.evidence,
                "critique": state.critique,
            }
        )

        st.subheader("Evaluation")
        st.json(state.metrics)

        st.subheader("Permutation Importance (Top Features)")
        st.dataframe(pd.DataFrame(state.explainability.get("permutation_importance", [])))

        st.subheader("Report Files")
        st.write(state.report)

        md_path = state.report.get("markdown_path")
        if md_path and Path(md_path).exists():
            st.download_button(
                "Download Markdown Report",
                data=Path(md_path).read_text(encoding="utf-8"),
                file_name="report.md",
                mime="text/markdown",
            )
