from __future__ import annotations

from typing import List

import pytest

from app.core.llm import HeuristicResearchLLM
from app.core.models import CompletionAssessment, PlanDraft, ToolSelection
from app.graph.builder import build_graph
from app.graph.state import create_initial_state
from app.tools.calculator import CalculatorTool
from tests.conftest import FakeLLM, FlakyTool, StaticTool, build_test_runtime


def test_graph_executes_multi_step_workflow(settings) -> None:
    llm = FakeLLM(
        plans=[
            [
                PlanDraft(description="Search the web for LangGraph guidance.", tool_hint="web_search"),
                PlanDraft(description="Query the internal database for FastAPI deployment notes.", tool_hint="database"),
            ]
        ],
        selections=[
            ToolSelection(tool_name="web_search", tool_input="langgraph guide", rationale="web"),
            ToolSelection(tool_name="database", tool_input="fastapi deployment", rationale="db"),
        ],
        assessments=[CompletionAssessment(decision="finalize", reason="Done")],
        summary="Integrated answer.",
    )
    runtime = build_test_runtime(
        settings=settings,
        llm=llm,
        tools=[
            StaticTool(
                "web_search",
                {
                    "provider": "mock",
                    "hits": [{"title": "LangGraph", "url": "https://example.com", "snippet": "State graphs", "source": "mock"}],
                },
            ),
            StaticTool(
                "database",
                {
                    "matches": [{"title": "FastAPI production deployment", "summary": "Use typed schemas"}],
                },
            ),
            StaticTool("calculator", {"expression": "1+1", "result": 2}),
        ],
    )
    graph = build_graph(runtime)
    state = create_initial_state(query="Build a research assistant", max_retries=settings.max_retries)
    final_state = graph.invoke(state)
    assert final_state["final_answer"].startswith("Integrated answer.")
    assert final_state["tools_used"] == ["web_search", "database"]
    assert len(final_state["tool_results"]) == 2


def test_graph_retries_and_recovers_from_tool_failure(settings) -> None:
    llm = FakeLLM(
        plans=[[PlanDraft(description="Search the web for current findings.", tool_hint="web_search")]],
        selections=[ToolSelection(tool_name="web_search", tool_input="current findings", rationale="web")],
        assessments=[CompletionAssessment(decision="finalize", reason="Recovered successfully.")],
        summary="Recovered answer.",
    )
    runtime = build_test_runtime(
        settings=settings,
        llm=llm,
        tools=[
            FlakyTool(failures_before_success=1),
            StaticTool("database", {"matches": []}),
            StaticTool("calculator", {"expression": "1+1", "result": 2}),
        ],
    )
    graph = build_graph(runtime)
    state = create_initial_state(query="Find research updates", max_retries=settings.max_retries)
    final_state = graph.invoke(state)
    assert final_state["final_answer"].startswith("Recovered answer.")
    assert len(final_state["tool_results"]) == 2
    assert any(result.status == "error" for result in final_state["tool_results"])
    assert any(result.status == "success" for result in final_state["tool_results"])


def test_graph_returns_graceful_fallback_after_repeated_failures(settings) -> None:
    llm = FakeLLM(
        plans=[[PlanDraft(description="Search the web for updates.", tool_hint="web_search")]],
        selections=[ToolSelection(tool_name="web_search", tool_input="updates", rationale="web")],
        summary="Fallback summary.",
    )
    runtime = build_test_runtime(
        settings=settings,
        llm=llm,
        tools=[
            FlakyTool(failures_before_success=10),
            StaticTool("database", {"matches": []}),
            StaticTool("calculator", {"expression": "1+1", "result": 2}),
        ],
    )
    graph = build_graph(runtime)
    state = create_initial_state(query="Find outage updates", max_retries=settings.max_retries)
    final_state = graph.invoke(state)
    assert "best partial result" in final_state["final_answer"]
    assert final_state["status"] == "completed"


def test_graph_appends_follow_up_step_when_needed(settings) -> None:
    llm = FakeLLM(
        plans=[[PlanDraft(description="Compute the answer.", tool_hint="calculator")]],
        selections=[ToolSelection(tool_name="calculator", tool_input="2 + 2", rationale="math")],
        assessments=[
            CompletionAssessment(
                decision="continue",
                reason="Need one more source-backed validation step.",
                follow_up_step="Validate the computed answer with a web search.",
                tool_hint="web_search",
            ),
            CompletionAssessment(decision="finalize", reason="Validated."),
        ],
        summary="Follow-up answer.",
    )
    runtime = build_test_runtime(
        settings=settings,
        llm=llm,
        tools=[
            StaticTool("web_search", {"provider": "mock", "hits": [{"title": "Validation hit"}]}),
            StaticTool("database", {"matches": []}),
            StaticTool("calculator", {"expression": "2+2", "result": 4}),
        ],
    )
    graph = build_graph(runtime)
    state = create_initial_state(query="What is 2 + 2 with evidence?", max_retries=settings.max_retries)
    final_state = graph.invoke(state)
    assert len(final_state["plan"]) == 2
    assert final_state["plan"][-1].description == "Validate the computed answer with a web search."
    assert final_state["final_answer"].startswith("Follow-up answer.")


def test_graph_passes_function_calls_to_the_calculator(settings) -> None:
    llm = FakeLLM(plans=[[PlanDraft(description="Calculate the requested value.", tool_hint="calculator")]])
    runtime = build_test_runtime(
        settings=settings,
        llm=llm,
        tools=[
            StaticTool("web_search", {"provider": "mock", "hits": []}),
            StaticTool("database", {"matches": []}),
            CalculatorTool(),
        ],
    )
    graph = build_graph(runtime)
    state = create_initial_state(query="What is sqrt(16) + 2^3?", max_retries=settings.max_retries)
    final_state = graph.invoke(state)
    assert final_state["tool_results"][0].tool_input == "sqrt(16) + 2^3"
    assert final_state["tool_results"][0].output["result"] == 12.0


def test_graph_finishes_offline_division_by_zero_query(settings) -> None:
    runtime = build_test_runtime(
        settings=settings,
        llm=HeuristicResearchLLM(),
        tools=[
            StaticTool("web_search", {"provider": "mock", "hits": []}),
            StaticTool("database", {"matches": []}),
            CalculatorTool(),
        ],
    )
    graph = build_graph(runtime)
    state = create_initial_state(query="What is 1/0?", max_retries=settings.max_retries)
    final_state = graph.invoke(state)
    assert "calculator failed: division by zero" in final_state["final_answer"]


class ScriptedTool(StaticTool):
    """A web_search stand-in that fails or succeeds per call, following outcomes (True = success)."""

    def __init__(self, outcomes: List[bool]) -> None:
        super().__init__("web_search", {"provider": "mock", "hits": []})
        self._outcomes = iter(outcomes)

    def run(self, tool_input: str) -> dict:
        if not next(self._outcomes):
            raise RuntimeError("Scripted search outage")
        return super().run(tool_input)


@pytest.mark.parametrize("max_plan_steps, max_retries", [(6, 2), (8, 3)])
def test_graph_completes_the_longest_run_the_settings_allow(settings, max_plan_steps, max_retries) -> None:
    # Every step fails max_retries times before it succeeds, and the last step's final failure exhausts the retries.
    settings = settings.model_copy(update={"max_plan_steps": max_plan_steps, "max_retries": max_retries})
    outcomes = ([False] * max_retries + [True]) * (max_plan_steps - 1) + [False] * (max_retries + 1)
    llm = FakeLLM(
        plans=[[PlanDraft(description=f"Search source {n}.", tool_hint="web_search") for n in range(max_plan_steps)]],
        summary="Fallback summary.",
    )
    runtime = build_test_runtime(settings=settings, llm=llm, tools=[ScriptedTool(outcomes)])
    graph = build_graph(runtime)
    state = create_initial_state(query="Find outage updates", max_retries=settings.max_retries)
    final_state = graph.invoke(state)
    assert len(final_state["tool_results"]) == len(outcomes)
    assert "best partial result" in final_state["final_answer"]


@pytest.mark.parametrize("overrides", [{"max_plan_steps": 0}, {"max_retries": -1}])
def test_graph_still_runs_with_out_of_range_settings(settings, overrides) -> None:
    # The planner treats fewer than one step as one and negative retries as none; the recursion limit must too.
    settings = settings.model_copy(update=overrides)
    runtime = build_test_runtime(
        settings=settings,
        llm=HeuristicResearchLLM(),
        tools=[
            StaticTool("web_search", {"provider": "mock", "hits": []}),
            StaticTool("database", {"matches": []}),
            CalculatorTool(),
        ],
    )
    graph = build_graph(runtime)
    state = create_initial_state(query="What is 1/0?", max_retries=settings.max_retries)
    final_state = graph.invoke(state)
    assert final_state["status"] == "completed"

