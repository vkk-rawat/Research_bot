from __future__ import annotations

import re

from app.core.models import PlanStep, ToolSelection
from app.core.runtime import AgentRuntime
from app.graph.state import ResearchState, build_intermediate_step


def _extract_math_expression(text: str) -> str:
    matches = re.findall(r"[0-9\.\+\-\*\/\^\(\)\s]+", text)
    expressions = [value.strip() for value in matches if value.strip()]
    return max(expressions, key=len) if expressions else ""


def _heuristic_selection(query: str, step: PlanStep) -> ToolSelection:
    combined = f"{query} {step.description}".lower()
    expression = _extract_math_expression(combined)
    if expression and any(op in expression for op in ("+", "-", "*", "/", "^")):
        return ToolSelection(
            tool_name="calculator",
            tool_input=expression,
            rationale="The current step includes a mathematical expression.",
        )
    if any(token in combined for token in ("database", "internal", "knowledge", "document", "record", "sqlite")):
        return ToolSelection(
            tool_name="database",
            tool_input=query,
            rationale="The current step points to internal research data.",
        )
    return ToolSelection(
        tool_name="web_search",
        tool_input=query,
        rationale="The current step needs external or general research context.",
    )


def tool_selector_node(state: ResearchState, runtime: AgentRuntime) -> dict:
    plan = state["plan"]
    if state["current_step"] >= len(plan):
        intermediate = build_intermediate_step(
            state,
            node="tool_selector_node",
            message="No remaining steps to execute.",
        )
        return {
            "status": "finalize",
            "intermediate_steps": state["intermediate_steps"] + [intermediate],
        }

    current_step = plan[state["current_step"]]
    selection = _heuristic_selection(state["query"], current_step)
    try:
        if not selection.tool_name or current_step.tool_hint not in runtime.tool_registry.names():
            selection = runtime.llm.select_tool(
                query=state["query"],
                current_step=current_step,
                tool_results=state["tool_results"],
            )
    except Exception:
        selection = _heuristic_selection(state["query"], current_step)

    if current_step.tool_hint in runtime.tool_registry.names():
        # The hint picks the tool. Keep the selection's input only if it was chosen for that same tool:
        # a calculator expression is the wrong input for web_search or database.
        tool_input = selection.tool_input if selection.tool_name == current_step.tool_hint else state["query"]
        selection = ToolSelection(
            tool_name=current_step.tool_hint,  # type: ignore[arg-type]
            tool_input=tool_input or state["query"],
            rationale="The plan included an explicit tool hint for this step.",
        )

    if selection.tool_name not in runtime.tool_registry.names():
        selection = _heuristic_selection(state["query"], current_step)

    intermediate = build_intermediate_step(
        state,
        node="tool_selector_node",
        message="Selected a tool for the active step.",
        metadata={"tool_name": selection.tool_name, "step_id": current_step.id},
    )
    runtime.logger.info(
        "Tool selector chose %s for request %s step %s",
        selection.tool_name,
        state["request_id"],
        current_step.id,
    )
    return {
        "selected_tool": selection.tool_name,
        "selected_tool_input": selection.tool_input,
        "status": "tool_selected",
        "intermediate_steps": state["intermediate_steps"] + [intermediate],
    }

