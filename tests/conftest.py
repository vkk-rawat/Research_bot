from __future__ import annotations

from pathlib import Path
from typing import List, Sequence

import pytest

from app.core.config import Settings
from app.core.llm import HeuristicResearchLLM, ResearchLLM
from app.core.models import CompletionAssessment, PlanDraft, PlanStep, ToolResult, ToolSelection
from app.core.runtime import AgentRuntime
from app.db.seed import seed_database
from app.tools.base import BaseResearchTool
from app.tools.registry import ToolRegistry


class FakeLLM(ResearchLLM):
    def __init__(
        self,
        plans: List[List[PlanDraft]] | None = None,
        selections: List[ToolSelection] | None = None,
        assessments: List[CompletionAssessment] | None = None,
        summary: str = "Final synthesized answer.",
    ) -> None:
        self._plans = plans or [[PlanDraft(description="Search the web for evidence.", tool_hint="web_search")]]
        self._selections = selections or [
            ToolSelection(tool_name="web_search", tool_input="default query", rationale="Default fake selection.")
        ]
        self._assessments = assessments or [
            CompletionAssessment(decision="finalize", reason="Enough evidence gathered.")
        ]
        self._summary = summary
        self.plan_calls = 0
        self.selection_calls = 0
        self.assessment_calls = 0

    def plan(
        self,
        query: str,
        completed_results: Sequence[ToolResult],
        current_plan: Sequence[PlanStep],
        error: str | None,
        max_steps: int,
    ) -> List[PlanDraft]:
        response = self._plans[min(self.plan_calls, len(self._plans) - 1)]
        self.plan_calls += 1
        return response[:max_steps]

    def select_tool(
        self,
        query: str,
        current_step: PlanStep,
        tool_results: Sequence[ToolResult],
    ) -> ToolSelection:
        response = self._selections[min(self.selection_calls, len(self._selections) - 1)]
        self.selection_calls += 1
        return response

    def assess_completion(
        self,
        query: str,
        plan: Sequence[PlanStep],
        current_step: PlanStep,
        tool_results: Sequence[ToolResult],
        max_steps: int,
    ) -> CompletionAssessment:
        response = self._assessments[min(self.assessment_calls, len(self._assessments) - 1)]
        self.assessment_calls += 1
        return response

    def summarize(
        self,
        query: str,
        plan: Sequence[PlanStep],
        tool_results: Sequence[ToolResult],
        fallback_reason: str | None = None,
    ) -> str:
        if fallback_reason:
            return f"{self._summary} Limitation: {fallback_reason}"
        return self._summary


class ExplodingLLM(FakeLLM):
    def plan(self, *args, **kwargs):  # type: ignore[override]
        raise ValueError("Malformed planner output")

    def select_tool(self, *args, **kwargs):  # type: ignore[override]
        raise ValueError("Malformed tool selection output")

    def assess_completion(self, *args, **kwargs):  # type: ignore[override]
        raise ValueError("Malformed assessment output")

    def summarize(self, *args, **kwargs):  # type: ignore[override]
        raise ValueError("Malformed summary output")


class StaticTool(BaseResearchTool):
    def __init__(self, name: str, payload: dict) -> None:
        self.name = name
        self.description = f"Static tool for {name}"
        self._payload = payload

    def run(self, tool_input: str) -> dict:
        response = dict(self._payload)
        response.setdefault("query", tool_input)
        return response


class FlakyTool(BaseResearchTool):
    name = "web_search"
    description = "Fails a configurable number of times before succeeding."

    def __init__(self, failures_before_success: int = 1) -> None:
        self._failures_before_success = failures_before_success
        self.calls = 0

    def run(self, tool_input: str) -> dict:
        self.calls += 1
        if self.calls <= self._failures_before_success:
            raise RuntimeError("Transient search outage")
        return {
            "query": tool_input,
            "provider": "mock",
            "hits": [
                {
                    "title": "Recovered result",
                    "url": "https://example.com/recovered",
                    "snippet": "Recovered after retry.",
                    "source": "mock_search",
                }
            ],
        }


@pytest.fixture()
def seeded_db_path(tmp_path: Path) -> Path:
    db_path = tmp_path / "test_research.db"
    seed_database(db_path)
    return db_path


@pytest.fixture()
def settings(seeded_db_path: Path) -> Settings:
    return Settings(
        llm_provider="openai",
        openai_api_key=None,
        db_path=seeded_db_path,
        max_retries=2,
        max_plan_steps=6,
    )


def build_test_runtime(
    settings: Settings,
    llm: ResearchLLM,
    tools: list[BaseResearchTool],
    search_provider_name: str = "mock",
) -> AgentRuntime:
    return AgentRuntime(
        settings=settings,
        llm=llm,
        fallback_llm=HeuristicResearchLLM(),
        tool_registry=ToolRegistry(tools=tools),
        logger_name="tests.agentic_research",
        search_provider_name=search_provider_name,
        db_path=settings.db_path.resolve(),
    )

