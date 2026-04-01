from __future__ import annotations

from typing import Dict

from app.tools.base import BaseResearchTool


class ToolRegistry:
    def __init__(self, tools: list[BaseResearchTool]) -> None:
        self._tools: Dict[str, BaseResearchTool] = {tool.name: tool for tool in tools}

    def get(self, tool_name: str) -> BaseResearchTool:
        if tool_name not in self._tools:
            raise KeyError(f"Unknown tool requested: {tool_name}")
        return self._tools[tool_name]

    def names(self) -> list[str]:
        return list(self._tools.keys())

