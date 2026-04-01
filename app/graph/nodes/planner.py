from __future__ import annotations

import logging
from typing import List

from app.core.models import PlanDraft, PlanStep, StepStatus
from app.core.runtime import AgentRuntime
from app.graph.state import ResearchState, build_intermediate_step


def _build_plan_steps(start_index: int, drafts: List[PlanDraft]) -> List[PlanStep]:
    return [
        PlanStep(
            id=f"step_{start_index + index + 1}",
            description=draft.description,
            status=StepStatus.PENDING,
            tool_hint=draft.tool_hint,
        )
        for index, draft in enumerate(drafts)
    ]


def planner_node(state: ResearchState, runtime: AgentRuntime) -> dict:
    logger = runtime.logger
    current_plan = list(state["plan"])
    current_step_index = state["current_step"]
    completed_steps = current_plan[:current_step_index]
    remaining_plan = current_plan[current_step_index:]
    is_retry = state["retry_count"] > 0 and bool(current_plan)

    try:
        drafts = runtime.llm.plan(
            query=state["query"],
            completed_results=state["tool_results"][:current_step_index],
            current_plan=remaining_plan,
            error=state["error"],
            max_steps=max(runtime.settings.max_plan_steps - len(completed_steps), 1),
        )
    except Exception as exc:
        logger.exception("Planner node failed; using heuristic fallback.")
        drafts = runtime.fallback_llm.plan(
            query=state["query"],
            completed_results=state["tool_results"][:current_step_index],
            current_plan=remaining_plan,
            error=f"{state['error'] or ''} {exc}".strip(),
            max_steps=max(runtime.settings.max_plan_steps - len(completed_steps), 1),
        )

    if is_retry:
        plan = completed_steps + _build_plan_steps(len(completed_steps), drafts)
        message = "Replanned the remaining work after a failure."
    else:
        plan = _build_plan_steps(0, drafts)
        current_step_index = 0
        message = "Created an execution plan from the user query."

    logger.info("Planner generated %s step(s) for request %s", len(plan), state["request_id"])
    intermediate = build_intermediate_step(
        state,
        node="planner_node",
        message=message,
        metadata={"plan_length": len(plan), "retry_count": state["retry_count"]},
    )
    return {
        "plan": plan,
        "current_step": current_step_index,
        "error": None,
        "status": "planned",
        "intermediate_steps": state["intermediate_steps"] + [intermediate],
        "selected_tool": "",
        "selected_tool_input": "",
    }

