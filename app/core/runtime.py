from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict
from uuid import uuid4

from app.core.config import Settings
from app.core.llm import HeuristicResearchLLM, ResearchLLM, create_llm
from app.core.logging import get_logger, setup_logging
from app.core.models import ResearchResponse
from app.db.seed import seed_database
from app.graph.state import ResearchState, create_initial_state
from app.tools.calculator import CalculatorTool
from app.tools.database import DatabaseTool
from app.tools.registry import ToolRegistry
from app.tools.web_search import WebSearchTool, create_search_provider


@dataclass
class AgentRuntime:
    settings: Settings
    llm: ResearchLLM
    fallback_llm: ResearchLLM
    tool_registry: ToolRegistry
    logger_name: str
    search_provider_name: str
    db_path: Path

    @property
    def logger(self):
        return get_logger(self.logger_name)


def create_runtime(settings: Settings | None = None) -> AgentRuntime:
    settings = settings or Settings()
    setup_logging(settings.log_level)
    db_path = settings.db_path.resolve()
    seed_database(db_path)

    search_provider = create_search_provider(settings.serpapi_api_key)
    registry = ToolRegistry(
        tools=[
            WebSearchTool(provider=search_provider, limit=settings.search_result_limit),
            DatabaseTool(db_path=db_path, limit=settings.search_result_limit),
            CalculatorTool(),
        ]
    )
    return AgentRuntime(
        settings=settings,
        llm=create_llm(settings),
        fallback_llm=HeuristicResearchLLM(),
        tool_registry=registry,
        logger_name="agentic_research",
        search_provider_name=search_provider.name,
        db_path=db_path,
    )


def run_query(graph: Any, runtime: AgentRuntime, query: str, request_id: str | None = None) -> ResearchResponse:
    state: ResearchState = create_initial_state(
        query=query,
        max_retries=runtime.settings.max_retries,
        request_id=request_id or str(uuid4()),
    )
    final_state: Dict[str, Any] = graph.invoke(state)
    steps = [step.description for step in final_state["plan"]]
    return ResearchResponse(
        answer=final_state["final_answer"],
        steps=steps,
        tools_used=final_state["tools_used"],
    )

