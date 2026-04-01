from __future__ import annotations

from app.tools.web_search import MockSearchProvider, create_search_provider


def test_mock_search_provider_returns_catalog_hits() -> None:
    provider = MockSearchProvider()
    results = provider.search("langgraph workflow", limit=3)
    assert results
    assert results[0]["source"] == "mock_search"


def test_provider_factory_defaults_to_mock() -> None:
    provider = create_search_provider(api_key=None)
    assert provider.name == "mock"

