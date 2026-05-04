from __future__ import annotations

from src.agent.cognitive_scaffold import (
    build_assumptions,
    build_hypotheses,
    build_initial_thoughts,
    build_milestones,
)
from src.agent.critic import critique_analysis
from src.agent.planner import plan_analysis as build_plan
from src.agent.state import AgentState
from src.agent.verifier import evaluate_evidence_quality
from src.tools.column_inference import infer_column_types, infer_task_type
from src.tools.data_loader import load_csv
from src.tools.eda import profile_dataframe
from src.tools.evaluation import evaluate_model as run_evaluation
from src.tools.explainability import explain_model as run_explainability
from src.tools.modeling import train_baseline_model
from src.tools.reporting import generate_report as build_report


def understand_task(state: AgentState) -> AgentState:
    state.thoughts = build_initial_thoughts(state.user_goal, state.target_column)
    state.milestones = build_milestones()
    state.log_action("understand_task", "Captured goal, initial thoughts, and milestones.")
    return state


def inspect_data(state: AgentState) -> AgentState:
    state.df = load_csv(state.dataset_path)
    state.profile = profile_dataframe(state.df)
    state.column_info = infer_column_types(state.df)
    state.dataset_summary = {
        "rows": int(state.df.shape[0]),
        "cols": int(state.df.shape[1]),
        "columns": list(state.df.columns),
    }
    if state.target_column:
        state.task_type = infer_task_type(state.df, state.target_column)
    state.assumptions = build_assumptions(state.dataset_summary, state.target_column)
    state.log_action("inspect_data", "Loaded dataset, profiled columns, inferred task type.")
    return state


def form_hypotheses(state: AgentState) -> AgentState:
    state.hypotheses = build_hypotheses(
        state.task_type,
        state.column_info.get("numeric", []),
        state.column_info.get("categorical", []),
    )
    state.log_action("form_hypotheses", "Generated hypotheses from inferred feature types.")
    return state


def plan_analysis(state: AgentState) -> AgentState:
    if not state.target_column:
        raise ValueError("target_column is required")
    state.plan = build_plan(state.profile, state.column_info, state.target_column)
    state.log_action("plan_analysis", "Created modeling plan (LLM optional, rule-based fallback).")
    return state


def execute_tools(state: AgentState) -> AgentState:
    state.model_bundle = train_baseline_model(
        df=state.df,
        target_column=state.target_column,
        task_type=state.task_type,
        plan=state.plan,
    )
    state.metrics = run_evaluation(
        state.model_bundle,
        task_type=state.task_type,
    )
    state.explainability = run_explainability(
        model_bundle=state.model_bundle,
        task_type=state.task_type,
    )
    state.log_action("execute_tools", "Trained baseline models, evaluated, and explained.")
    return state


def evaluate_evidence(state: AgentState) -> AgentState:
    state.evidence = evaluate_evidence_quality(state.metrics, state.explainability)
    state.log_action("evaluate_evidence", "Validated evidence coverage and confidence score.")
    return state


def critique_result(state: AgentState) -> AgentState:
    state.critique = critique_analysis(
        assumptions=state.assumptions,
        hypotheses=state.hypotheses,
        evidence=state.evidence,
        metrics=state.metrics,
    )
    state.final_summary = (
        f"Goal: {state.user_goal}. Best model: {state.metrics.get('best_model')}. "
        f"Evidence confidence: {state.evidence.get('confidence_score')}."
    )
    state.log_action("critique_result", "Produced critique, risks, and recommendations.")
    return state


def generate_report(state: AgentState) -> AgentState:
    out_dir = state.ensure_output_dir()
    state.log_action("generate_report", "Generating markdown and HTML report artifacts.")
    state.report = build_report(
        output_dir=out_dir,
        profile=state.profile,
        column_info=state.column_info,
        plan=state.plan,
        metrics=state.metrics,
        explainability=state.explainability,
        target_column=state.target_column or "",
        task_type=state.task_type or "unknown",
        user_goal=state.user_goal,
        scaffold={
            "thoughts": state.thoughts,
            "assumptions": state.assumptions,
            "hypotheses": state.hypotheses,
            "milestones": state.milestones,
            "actions_taken": state.actions_taken,
            "action_timeline": state.action_timeline,
            "evidence": state.evidence,
            "critique": state.critique,
            "final_summary": state.final_summary,
        },
    )
    return state
