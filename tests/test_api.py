from __future__ import annotations

from fastapi.testclient import TestClient

from app.core.models import CompletionAssessment, PlanDraft, ToolSelection
from app.main import create_app
from app.graph.builder import build_graph
from tests.conftest import FakeLLM, StaticTool, build_test_runtime


def test_api_endpoints(settings, monkeypatch) -> None:
    llm = FakeLLM(
        plans=[[PlanDraft(description="Search for research findings.", tool_hint="web_search")]],
        selections=[ToolSelection(tool_name="web_search", tool_input="research findings", rationale="web")],
        assessments=[CompletionAssessment(decision="finalize", reason="Done.")],
        summary="API summary.",
    )
    runtime = build_test_runtime(
        settings=settings,
        llm=llm,
        tools=[
            StaticTool(
                "web_search",
                {"provider": "mock", "hits": [{"title": "Finding", "url": "https://example.com", "snippet": "Snippet"}]},
            ),
            StaticTool("database", {"matches": []}),
            StaticTool("calculator", {"expression": "1+1", "result": 2}),
        ],
    )
    graph = build_graph(runtime)

    monkeypatch.setattr("app.main.create_runtime", lambda settings: runtime)
    monkeypatch.setattr("app.main.build_graph", lambda runtime: graph)

    app = create_app()
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["search_provider"] == "mock"

        response = client.post("/research", json={"query": "Research LangGraph"})
        assert response.status_code == 200
        payload = response.json()
        assert payload["answer"].startswith("API summary.")
        assert payload["tools_used"] == ["web_search"]

