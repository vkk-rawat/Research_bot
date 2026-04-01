from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict


class BaseResearchTool(ABC):
    name: str
    description: str

    @abstractmethod
    def run(self, tool_input: str) -> Dict[str, Any]:
        raise NotImplementedError

