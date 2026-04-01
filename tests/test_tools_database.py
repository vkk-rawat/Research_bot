from __future__ import annotations

from app.tools.database import DatabaseTool


def test_database_tool_returns_seeded_matches(seeded_db_path) -> None:
    tool = DatabaseTool(db_path=seeded_db_path)
    result = tool.run("Find LangGraph workflow guidance")
    assert result["matches"]
    assert any("LangGraph" in item["title"] for item in result["matches"])

