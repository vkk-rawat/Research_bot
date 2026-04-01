from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional

import requests

from app.tools.base import BaseResearchTool


class SearchProvider(ABC):
    name: str

    @abstractmethod
    def search(self, query: str, limit: int = 5) -> List[dict]:
        raise NotImplementedError


class MockSearchProvider(SearchProvider):
    name = "mock"

    _CATALOG = (
        {
            "title": "LangGraph multi-step orchestration guide",
            "url": "https://example.com/langgraph-orchestration",
            "snippet": "LangGraph is commonly used for stateful planner-tool-evaluator workflows with conditional edges.",
            "keywords": {"langgraph", "graph", "agent", "workflow"},
        },
        {
            "title": "FastAPI production checklist",
            "url": "https://example.com/fastapi-production",
            "snippet": "FastAPI services often ship with typed schemas, health checks, and structured logging.",
            "keywords": {"fastapi", "api", "production"},
        },
        {
            "title": "SQLite retrieval patterns",
            "url": "https://example.com/sqlite-retrieval",
            "snippet": "SQLite works well for local document retrieval and deterministic testing.",
            "keywords": {"sqlite", "database", "retrieval"},
        },
        {
            "title": "Agent retry strategies",
            "url": "https://example.com/agent-retries",
            "snippet": "Bounded retries and graceful fallbacks improve agent reliability when tools fail.",
            "keywords": {"retry", "retries", "reliability", "failure"},
        },
    )

    def search(self, query: str, limit: int = 5) -> List[dict]:
        lowered_terms = set(query.lower().split())
        results = []
        for item in self._CATALOG:
            if lowered_terms.intersection(item["keywords"]):
                results.append(
                    {
                        "title": item["title"],
                        "url": item["url"],
                        "snippet": item["snippet"],
                        "source": "mock_search",
                    }
                )
        if not results:
            results.append(
                {
                    "title": "General research result",
                    "url": "https://example.com/general-research",
                    "snippet": f"Mock search result for query: {query}",
                    "source": "mock_search",
                }
            )
        return results[:limit]


class SerpApiSearchProvider(SearchProvider):
    name = "serpapi"

    def __init__(self, api_key: str) -> None:
        self._api_key = api_key

    def search(self, query: str, limit: int = 5) -> List[dict]:
        response = requests.get(
            "https://serpapi.com/search.json",
            params={
                "engine": "google",
                "q": query,
                "api_key": self._api_key,
                "num": limit,
            },
            timeout=20,
        )
        response.raise_for_status()
        payload = response.json()
        organic_results = payload.get("organic_results", [])
        results = []
        for item in organic_results[:limit]:
            results.append(
                {
                    "title": item.get("title", ""),
                    "url": item.get("link", ""),
                    "snippet": item.get("snippet", ""),
                    "source": "serpapi",
                }
            )
        return results


class WebSearchTool(BaseResearchTool):
    name = "web_search"
    description = "Search the web through a provider abstraction."

    def __init__(self, provider: SearchProvider, limit: int = 5) -> None:
        self.provider = provider
        self._limit = limit

    def run(self, tool_input: str) -> Dict[str, object]:
        hits = self.provider.search(tool_input, limit=self._limit)
        return {
            "query": tool_input,
            "provider": self.provider.name,
            "hits": hits,
        }


def create_search_provider(api_key: Optional[str]) -> SearchProvider:
    if api_key:
        return SerpApiSearchProvider(api_key=api_key)
    return MockSearchProvider()
