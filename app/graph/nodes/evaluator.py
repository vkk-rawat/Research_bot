from __future__ import annotations

from app.core.models import CompletionAssessment, PlanStep
from app.core.runtime import AgentRuntime
from app.graph.state import ResearchState, build_intermediate_step


def _default_assessment() -> CompletionAssessment:
    return CompletionAssessment(
        decision="finalize",
        reason="The plan has no more steps and the gathered results can be summarized.",
    )


def evaluator_node(state: ResearchState, runtime: AgentRuntime) -> dict:
    if state["error"]:
        intermediate = build_intermediate_step(
            state,
            node="evaluator_node",
            message="Detected an execution error and requested a retry.",
            metadata={"error": state["error"]},
        )
        return {
            "status": "retry",
            "intermediate_steps": state["intermediate_steps"] + [intermediate],
        }

    plan = list(state["plan"])
    current_step_index = state["current_step"]
    if current_step_index + 1 < len(plan):
        next_step_index = current_step_index + 1
        intermediate = build_intermediate_step(
            state,
            node="evaluator_node",
            message="Advancing to the next planned step.",
            metadata={"next_step_id": plan[next_step_index].id},
        )
        return {
            "current_step": next_step_index,
            "status": "continue",
            "selected_tool": "",
            "selected_tool_input": "",
            "intermediate_steps": state["intermediate_steps"] + [intermediate],
        }

    if not plan:
        intermediate = build_intermediate_step(
            state,
            node="evaluator_node",
            message="No plan was available, so the workflow will finalize.",
        )
        return {
            "status": "finalize",
            "intermediate_steps": state["intermediate_steps"] + [intermediate],
        }

    current_step = plan[current_step_index]
    try:
        assessment = runtime.llm.assess_completion(
            query=state["query"],
            plan=plan,
            current_step=current_step,
            tool_results=state["tool_results"],
            max_steps=runtime.settings.max_plan_steps,
        )
    except Exception:
        assessment = runtime.fallback_llm.assess_completion(
            query=state["query"],
            plan=plan,
            current_step=current_step,
            tool_results=state["tool_results"],
            max_steps=runtime.settings.max_plan_steps,
        )

    if (
        assessment.decision == "continue"
        and assessment.follow_up_step
        and len(plan) < runtime.settings.max_plan_steps
    ):
        new_step = PlanStep(
            id=f"step_{len(plan) + 1}",
            description=assessment.follow_up_step,
            tool_hint=assessment.tool_hint,
        )
        plan.append(new_step)
        intermediate = build_intermediate_step(
            state,
            node="evaluator_node",
            message="Added a focused follow-up step before finalizing.",
            metadata={"new_step_id": new_step.id, "reason": assessment.reason},
        )
        return {
            "plan": plan,
            "current_step": len(plan) - 1,
            "status": "continue",
            "selected_tool": "",
            "selected_tool_input": "",
            "intermediate_steps": state["intermediate_steps"] + [intermediate],
        }

    intermediate = build_intermediate_step(
        state,
        node="evaluator_node",
        message="All required work is complete and the workflow can finalize.",
        metadata={"reason": assessment.reason if assessment else _default_assessment().reason},
    )
    return {
        "status": "finalize",
        "selected_tool": "",
        "selected_tool_input": "",
        "intermediate_steps": state["intermediate_steps"] + [intermediate],
    }

