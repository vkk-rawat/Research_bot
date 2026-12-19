from __future__ import annotations

import pytest

from app.core.llm import _extract_math_expression
from app.core.models import CompletionAssessment, PlanDraft, PlanStep, StepStatus, ToolResult, ToolSelection
from app.graph.nodes.evaluator import evaluator_node
from app.graph.nodes.planner import planner_node
from app.graph.nodes.retry import retry_node
from app.graph.nodes.tool_selector import tool_selector_node
from app.graph.state import create_initial_state
from tests.conftest import ExplodingLLM, FakeLLM, StaticTool, build_test_runtime


def test_planner_node_uses_fallback_when_primary_llm_fails(settings) -> None:
    runtime = build_test_runtime(
        settings=settings,
        llm=ExplodingLLM(),
        tools=[StaticTool("web_search", {"provider": "mock", "hits": []})],
    )
    state = create_initial_state(query="Build a LangGraph API", max_retries=settings.max_retries)
    result = planner_node(state, runtime)
    assert result["plan"]
    assert result["status"] == "planned"


def test_tool_selector_uses_llm_selection(settings) -> None:
    llm = FakeLLM(
        selections=[
            ToolSelection(tool_name="database", tool_input="langgraph", rationale="Use database"),
        ]
    )
    runtime = build_test_runtime(
        settings=settings,
        llm=llm,
        tools=[
            StaticTool("web_search", {"provider": "mock", "hits": []}),
            StaticTool("database", {"matches": []}),
            StaticTool("calculator", {"result": 1, "expression": "1"}),
        ],
    )
    state = create_initial_state(query="Use internal docs", max_retries=settings.max_retries)
    state["plan"] = [PlanStep(id="step_1", description="Check the internal database for LangGraph guidance.")]
    result = tool_selector_node(state, runtime)
    assert result["selected_tool"] == "database"
    assert result["selected_tool_input"] == "langgraph"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("build a production-ready langgraph research assistant", ""),
        ("what is sqrt(16) + 2^3?", "sqrt(16) + 2^3"),
        ("estimate 12 * (3 + 4) hours of compute", "12 * (3 + 4)"),
        ("in 2024, what is 12 * (3 + 4)?", "12 * (3 + 4)"),
        ("what is 2.5 * 4?", "2.5 * 4"),
        ("2 + 3 round trips", "2 + 3"),
        ("keep a log (3 * 8) of my hours", "(3 * 8)"),
        ("what is (-5)?", "(-5)"),
        ("calculate 3 * 4 e.g. for a dozen eggs", "3 * 4"),
    ],
)
def test_extract_math_expression(text: str, expected: str) -> None:
    assert _extract_math_expression(text) == expected


@pytest.mark.parametrize(
    ("query", "tool_hint", "expected_input"),
    [
        (
            "Build a production-ready LangGraph research assistant",
            "web_search",
            "Build a production-ready LangGraph research assistant",
        ),
        ("Estimate 12 * (3 + 4) hours of compute", "database", "Estimate 12 * (3 + 4) hours of compute"),
        ("What is sqrt(16) + 2^3?", "calculator", "sqrt(16) + 2^3"),
    ],
)
def test_tool_selector_gives_hinted_tool_a_matching_input(
    settings, query: str, tool_hint: str, expected_input: str
) -> None:
    runtime = build_test_runtime(
        settings=settings,
        llm=FakeLLM(),
        tools=[
            StaticTool("web_search", {"provider": "mock", "hits": []}),
            StaticTool("database", {"matches": []}),
            StaticTool("calculator", {"result": 1, "expression": "1"}),
        ],
    )
    state = create_initial_state(query=query, max_retries=settings.max_retries)
    state["plan"] = [PlanStep(id="step_1", description="Work on this step.", tool_hint=tool_hint)]
    result = tool_selector_node(state, runtime)
    assert result["selected_tool"] == tool_hint
    assert result["selected_tool_input"] == expected_input


def test_evaluator_appends_follow_up_step(settings) -> None:
    llm = FakeLLM(
        assessments=[
            CompletionAssessment(
                decision="continue",
                reason="One more validation step is needed.",
                follow_up_step="Validate the findings with a final web search.",
                tool_hint="web_search",
            )
        ]
    )
    runtime = build_test_runtime(
        settings=settings,
        llm=llm,
        tools=[StaticTool("web_search", {"provider": "mock", "hits": []})],
    )
    state = create_initial_state(query="Research agent reliability", max_retries=settings.max_retries)
    state["plan"] = [PlanStep(id="step_1", description="Search for retry best practices.", status=StepStatus.COMPLETED)]
    result = evaluator_node(state, runtime)
    assert result["status"] == "continue"
    assert len(result["plan"]) == 2
    assert result["plan"][-1].description == "Validate the findings with a final web search."


def test_retry_node_switches_to_fallback_after_max_retries(settings) -> None:
    runtime = build_test_runtime(
        settings=settings,
        llm=FakeLLM(),
        tools=[StaticTool("web_search", {"provider": "mock", "hits": []})],
    )
    state = create_initial_state(query="Research agents", max_retries=settings.max_retries)
    state["plan"] = [PlanStep(id="step_1", description="Search the web")]
    state["error"] = "Search failed"
    state["retry_count"] = settings.max_retries
    result = retry_node(state, runtime)
    assert result["status"] == "finalize"
    assert "best partial result" in result["final_answer"]

