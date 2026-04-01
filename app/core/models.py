from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class StepStatus(str, Enum):
    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"


class PlanStep(BaseModel):
    id: str
    description: str
    status: StepStatus = StepStatus.PENDING
    tool_hint: Optional[str] = None


class ToolResult(BaseModel):
    step_id: str
    tool_name: str
    tool_input: str
    status: Literal["success", "error"] = "success"
    output: Dict[str, Any] = Field(default_factory=dict)
    summary: str


class IntermediateStep(BaseModel):
    node: str
    message: str
    current_step: int = 0
    metadata: Dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class PlanDraft(BaseModel):
    description: str
    tool_hint: Optional[str] = None


class PlanningResponse(BaseModel):
    steps: List[PlanDraft] = Field(default_factory=list)


class ToolSelection(BaseModel):
    tool_name: Literal["web_search", "database", "calculator"]
    tool_input: str
    rationale: str


class CompletionAssessment(BaseModel):
    decision: Literal["continue", "finalize"] = "finalize"
    reason: str
    follow_up_step: Optional[str] = None
    tool_hint: Optional[str] = None


class FinalAnswerPayload(BaseModel):
    answer: str


class ResearchRequest(BaseModel):
    query: str = Field(..., min_length=1)


class ResearchResponse(BaseModel):
    answer: str
    steps: List[str]
    tools_used: List[str]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    llm_provider: str
    search_provider: str
    database: str

