from __future__ import annotations

from langgraph.graph import END, StateGraph

from app.core.runtime import AgentRuntime
from app.graph.nodes.evaluator import evaluator_node
from app.graph.nodes.final import final_node
from app.graph.nodes.planner import planner_node
from app.graph.nodes.retry import retry_node
from app.graph.nodes.tool_execution import tool_execution_node
from app.graph.nodes.tool_selector import tool_selector_node
from app.graph.state import ResearchState


def _route_from_evaluator(state: ResearchState) -> str:
    if state["status"] == "retry":
        return "retry_node"
    if state["status"] == "continue":
        return "tool_selector_node"
    return "final_node"


def _route_from_retry(state: ResearchState) -> str:
    if state["status"] == "finalize":
        return "final_node"
    return "planner_node"


def build_graph(runtime: AgentRuntime):
    workflow = StateGraph(ResearchState)
    workflow.add_node("planner_node", lambda state: planner_node(state, runtime))
    workflow.add_node("tool_selector_node", lambda state: tool_selector_node(state, runtime))
    workflow.add_node("tool_execution_node", lambda state: tool_execution_node(state, runtime))
    workflow.add_node("evaluator_node", lambda state: evaluator_node(state, runtime))
    workflow.add_node("retry_node", lambda state: retry_node(state, runtime))
    workflow.add_node("final_node", lambda state: final_node(state, runtime))

    workflow.set_entry_point("planner_node")
    workflow.add_edge("planner_node", "tool_selector_node")
    workflow.add_edge("tool_selector_node", "tool_execution_node")
    workflow.add_edge("tool_execution_node", "evaluator_node")
    workflow.add_conditional_edges(
        "evaluator_node",
        _route_from_evaluator,
        {
            "tool_selector_node": "tool_selector_node",
            "retry_node": "retry_node",
            "final_node": "final_node",
        },
    )
    workflow.add_conditional_edges(
        "retry_node",
        _route_from_retry,
        {
            "planner_node": "planner_node",
            "final_node": "final_node",
        },
    )
    workflow.add_edge("final_node", END)
    return workflow.compile()
