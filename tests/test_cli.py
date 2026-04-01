from __future__ import annotations

from typer.testing import CliRunner

from app.cli import cli
from app.core.models import CompletionAssessment, PlanDraft, ToolSelection
from app.graph.builder import build_graph
from tests.conftest import FakeLLM, StaticTool, build_test_runtime


def test_cli_research_command(settings, monkeypatch) -> None:
    llm = FakeLLM(
        plans=[[PlanDraft(description="Search for CLI findings.", tool_hint="web_search")]],
        selections=[ToolSelection(tool_name="web_search", tool_input="cli findings", rationale="web")],
        assessments=[CompletionAssessment(decision="finalize", reason="Done.")],
        summary="CLI summary.",
    )
    runtime = build_test_runtime(
        settings=settings,
        llm=llm,
        tools=[
            StaticTool("web_search", {"provider": "mock", "hits": [{"title": "CLI", "url": "https://example.com"}]}),
            StaticTool("database", {"matches": []}),
            StaticTool("calculator", {"expression": "1+1", "result": 2}),
        ],
    )
    graph = build_graph(runtime)

    monkeypatch.setattr("app.cli.create_runtime", lambda settings: runtime)
    monkeypatch.setattr("app.cli.build_graph", lambda runtime: graph)

    runner = CliRunner()
    result = runner.invoke(cli, ["research", "Explain LangGraph"])
    assert result.exit_code == 0
    assert "CLI summary." in result.stdout
