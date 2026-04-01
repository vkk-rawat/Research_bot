from __future__ import annotations

from typing import Dict, List, Literal, Optional
from uuid import uuid4

from typing_extensions import TypedDict

from app.core.models import IntermediateStep, PlanStep, ToolResult


EvaluationDecision = Literal["continue", "retry", "finalize"]


class ResearchState(TypedDict):
    query: str
    plan: List[PlanStep]
    current_step: int
    tool_results: List[ToolResult]
    intermediate_steps: List[IntermediateStep]
    final_answer: str
    error: Optional[str]
    selected_tool: str
    selected_tool_input: str
    retry_count: int
    max_retries: int
    tools_used: List[str]
    request_id: str
    status: str


def create_initial_state(query: str, max_retries: int = 2, request_id: Optional[str] = None) -> ResearchState:
    return {
        "query": query,
        "plan": [],
        "current_step": 0,
        "tool_results": [],
        "intermediate_steps": [],
        "final_answer": "",
        "error": None,
        "selected_tool": "",
        "selected_tool_input": "",
        "retry_count": 0,
        "max_retries": max_retries,
        "tools_used": [],
        "request_id": request_id or str(uuid4()),
        "status": "initialized",
    }


def build_intermediate_step(
    state: ResearchState,
    node: str,
    message: str,
    metadata: Optional[Dict[str, object]] = None,
) -> IntermediateStep:
    return IntermediateStep(
        node=node,
        message=message,
        current_step=state["current_step"],
        metadata=metadata or {},
    )

