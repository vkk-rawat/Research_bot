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
    # The longest run the settings allow: every plan step fails max_retries times (5 supersteps each: select, execute,
    # evaluate, retry, replan) and then succeeds (3), except the last, whose final failure ends the run at retry (4).
    # With planner and final that is steps * (5 * retries + 3) + 3 supersteps (81 by default, past LangGraph's default
    # limit of 25), and a run completes only if the limit exceeds its length. The planner makes at least one step.
    steps = max(runtime.settings.max_plan_steps, 1)
    retries = max(runtime.settings.max_retries, 0)
    return workflow.compile().with_config(recursion_limit=steps * (5 * retries + 3) + 4)
