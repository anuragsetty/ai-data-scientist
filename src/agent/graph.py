from __future__ import annotations

from collections.abc import Callable

from src.agent.state import AgentState
from src.agent.nodes import (
    critique_result,
    evaluate_evidence,
    execute_tools,
    form_hypotheses,
    generate_report,
    plan_analysis,
    inspect_data,
    understand_task,
)

WorkflowStep = Callable[[AgentState], AgentState]


def run_sequential_workflow(state: AgentState) -> AgentState:
    steps: list[WorkflowStep] = [
        understand_task,
        inspect_data,
        form_hypotheses,
        plan_analysis,
        execute_tools,
        evaluate_evidence,
        critique_result,
        generate_report,
    ]
    for step in steps:
        state = step(state)
    return state


def build_langgraph_if_available():
    try:
        from langgraph.graph import END, StateGraph
    except Exception:
        return None

    workflow = StateGraph(AgentState)
    workflow.add_node("understand_task", understand_task)
    workflow.add_node("inspect_data", inspect_data)
    workflow.add_node("form_hypotheses", form_hypotheses)
    workflow.add_node("plan_analysis", plan_analysis)
    workflow.add_node("execute_tools", execute_tools)
    workflow.add_node("evaluate_evidence", evaluate_evidence)
    workflow.add_node("critique_result", critique_result)
    workflow.add_node("generate_report", generate_report)

    workflow.set_entry_point("understand_task")
    workflow.add_edge("understand_task", "inspect_data")
    workflow.add_edge("inspect_data", "form_hypotheses")
    workflow.add_edge("form_hypotheses", "plan_analysis")
    workflow.add_edge("plan_analysis", "execute_tools")
    workflow.add_edge("execute_tools", "evaluate_evidence")
    workflow.add_edge("evaluate_evidence", "critique_result")
    workflow.add_edge("critique_result", "generate_report")
    workflow.add_edge("generate_report", END)
    return workflow.compile()


def run_workflow(state: AgentState, prefer_langgraph: bool = True) -> AgentState:
    if prefer_langgraph:
        graph = build_langgraph_if_available()
        if graph is not None:
            return graph.invoke(state)
    return run_sequential_workflow(state)
