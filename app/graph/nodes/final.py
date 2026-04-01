from __future__ import annotations

from typing import List

from app.core.runtime import AgentRuntime
from app.graph.state import ResearchState, build_intermediate_step


def _collect_limitations(state: ResearchState, runtime: AgentRuntime) -> str | None:
    limitations: List[str] = []
    if runtime.search_provider_name == "mock" and "web_search" in state["tools_used"]:
        limitations.append("Web search used the mock provider, so external results are illustrative.")
    if state["error"]:
        limitations.append(f"Latest error: {state['error']}")
    if state["final_answer"]:
        limitations.append(state["final_answer"])
    return " ".join(limitations) if limitations else None


def final_node(state: ResearchState, runtime: AgentRuntime) -> dict:
    fallback_reason = _collect_limitations(state, runtime)
    try:
        answer = runtime.llm.summarize(
            query=state["query"],
            plan=state["plan"],
            tool_results=state["tool_results"],
            fallback_reason=fallback_reason,
        )
    except Exception:
        answer = runtime.fallback_llm.summarize(
            query=state["query"],
            plan=state["plan"],
            tool_results=state["tool_results"],
            fallback_reason=fallback_reason,
        )

    intermediate = build_intermediate_step(
        state,
        node="final_node",
        message="Synthesized the final response.",
        metadata={"tools_used": state["tools_used"]},
    )
    runtime.logger.info("Finalized request %s", state["request_id"])
    return {
        "final_answer": answer,
        "status": "completed",
        "intermediate_steps": state["intermediate_steps"] + [intermediate],
    }

