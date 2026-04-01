from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List

from app.db.seed import fetch_documents
from app.tools.base import BaseResearchTool


class DatabaseTool(BaseResearchTool):
    name = "database"
    description = "Query the seeded SQLite research document store."

    def __init__(self, db_path: Path, limit: int = 5) -> None:
        self._db_path = db_path
        self._limit = limit

    def run(self, tool_input: str) -> Dict[str, List[dict]]:
        terms = self._extract_terms(tool_input)
        documents = fetch_documents(self._db_path, terms=terms, limit=self._limit)
        return {
            "query": tool_input,
            "matches": documents,
        }

    @staticmethod
    def _extract_terms(tool_input: str) -> list[str]:
        return [token for token in re.findall(r"[A-Za-z][A-Za-z\-]+", tool_input.lower()) if len(token) > 2][:5]

