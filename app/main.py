from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.config import Settings
from app.core.models import HealthResponse, ResearchRequest, ResearchResponse
from app.core.runtime import AgentRuntime, create_runtime, run_query
from app.graph.builder import build_graph


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings()
    runtime = create_runtime(settings)
    graph = build_graph(runtime)
    app.state.runtime = runtime
    app.state.graph = graph
    yield


def create_app() -> FastAPI:
    application = FastAPI(title="Agentic Research Assistant", lifespan=lifespan)

    @application.get("/health", response_model=HealthResponse)
    async def health_check() -> HealthResponse:
        runtime: AgentRuntime = application.state.runtime
        return HealthResponse(
            llm_provider=runtime.settings.llm_provider,
            search_provider=runtime.search_provider_name,
            database=str(runtime.db_path),
        )

    @application.post("/research", response_model=ResearchResponse)
    async def research(request: ResearchRequest) -> ResearchResponse:
        runtime: AgentRuntime = application.state.runtime
        graph = application.state.graph
        return run_query(graph=graph, runtime=runtime, query=request.query)

    return application


app = create_app()

