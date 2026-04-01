from __future__ import annotations

from typing import Any, Dict

from app.core.models import StepStatus, ToolResult
from app.core.runtime import AgentRuntime
from app.graph.state import ResearchState, build_intermediate_step


def _summarize_tool_output(tool_name: str, output: Dict[str, Any]) -> str:
    if tool_name == "calculator":
        return f"{output['expression']} = {output['result']}"
    if tool_name == "database":
        matches = output.get("matches", [])
        if not matches:
            return "No internal database matches were found."
        titles = ", ".join(match["title"] for match in matches[:3])
        return f"Found {len(matches)} internal document(s): {titles}"
    hits = output.get("hits", [])
    if not hits:
        return "Web search returned no hits."
    titles = ", ".join(hit["title"] for hit in hits[:3])
    provider = output.get("provider", "unknown")
    return f"Web search via {provider} returned {len(hits)} hit(s): {titles}"


def tool_execution_node(state: ResearchState, runtime: AgentRuntime) -> dict:
    plan = list(state["plan"])
    if state["current_step"] >= len(plan):
        intermediate = build_intermediate_step(
            state,
            node="tool_execution_node",
            message="Skipped tool execution because no active plan step remained.",
        )
        return {
            "status": "finalize",
            "intermediate_steps": state["intermediate_steps"] + [intermediate],
        }

    current_step = plan[state["current_step"]]
    tool_name = state["selected_tool"]
    tool_input = state["selected_tool_input"] or state["query"]
    tool = runtime.tool_registry.get(tool_name)
    tools_used = list(state["tools_used"])
    if tool_name not in tools_used:
        tools_used.append(tool_name)

    try:
        output = tool.run(tool_input)
        summary = _summarize_tool_output(tool_name, output)
        plan[state["current_step"]] = current_step.model_copy(update={"status": StepStatus.COMPLETED})
        tool_result = ToolResult(
            step_id=current_step.id,
            tool_name=tool_name,
            tool_input=tool_input,
            output=output,
            summary=summary,
            status="success",
        )
        runtime.logger.info(
            "Tool %s executed successfully for request %s step %s",
            tool_name,
            state["request_id"],
            current_step.id,
        )
        intermediate = build_intermediate_step(
            state,
            node="tool_execution_node",
            message="Executed the selected tool successfully.",
            metadata={"tool_name": tool_name, "step_id": current_step.id},
        )
        return {
            "plan": plan,
            "tool_results": state["tool_results"] + [tool_result],
            "tools_used": tools_used,
            "retry_count": 0,
            "error": None,
            "status": "step_executed",
            "intermediate_steps": state["intermediate_steps"] + [intermediate],
        }
    except Exception as exc:
        plan[state["current_step"]] = current_step.model_copy(update={"status": StepStatus.FAILED})
        tool_result = ToolResult(
            step_id=current_step.id,
            tool_name=tool_name,
            tool_input=tool_input,
            output={"error": str(exc)},
            summary=f"{tool_name} failed: {exc}",
            status="error",
        )
        runtime.logger.exception(
            "Tool %s failed for request %s step %s",
            tool_name,
            state["request_id"],
            current_step.id,
        )
        intermediate = build_intermediate_step(
            state,
            node="tool_execution_node",
            message="The selected tool failed.",
            metadata={"tool_name": tool_name, "step_id": current_step.id, "error": str(exc)},
        )
        return {
            "plan": plan,
            "tool_results": state["tool_results"] + [tool_result],
            "tools_used": tools_used,
            "error": str(exc),
            "status": "error",
            "intermediate_steps": state["intermediate_steps"] + [intermediate],
        }

