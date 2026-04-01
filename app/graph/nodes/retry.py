from __future__ import annotations

from app.core.models import StepStatus
from app.core.runtime import AgentRuntime
from app.graph.state import ResearchState, build_intermediate_step


def retry_node(state: ResearchState, runtime: AgentRuntime) -> dict:
    next_retry_count = state["retry_count"] + 1
    plan = list(state["plan"])
    if state["current_step"] < len(plan):
        plan[state["current_step"]] = plan[state["current_step"]].model_copy(update={"status": StepStatus.PENDING})

    if next_retry_count > state["max_retries"]:
        message = (
            f"I could not complete the research workflow after {state['max_retries']} retries on "
            f"step {state['current_step'] + 1}. I am returning the best partial result collected so far."
        )
        intermediate = build_intermediate_step(
            state,
            node="retry_node",
            message="Exceeded the retry budget and switched to graceful fallback.",
            metadata={"error": state["error"], "retry_count": next_retry_count},
        )
        return {
            "retry_count": next_retry_count,
            "plan": plan,
            "final_answer": message,
            "status": "finalize",
            "selected_tool": "",
            "selected_tool_input": "",
            "intermediate_steps": state["intermediate_steps"] + [intermediate],
        }

    intermediate = build_intermediate_step(
        state,
        node="retry_node",
        message="Retrying the active step after a failure.",
        metadata={"error": state["error"], "retry_count": next_retry_count},
    )
    runtime.logger.warning(
        "Retrying request %s step %s (retry %s)",
        state["request_id"],
        state["current_step"] + 1,
        next_retry_count,
    )
    return {
        "retry_count": next_retry_count,
        "plan": plan,
        "status": "retrying",
        "selected_tool": "",
        "selected_tool_input": "",
        "intermediate_steps": state["intermediate_steps"] + [intermediate],
    }

