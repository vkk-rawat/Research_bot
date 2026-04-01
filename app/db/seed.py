from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterable, Tuple


SAMPLE_DOCUMENTS: Tuple[Tuple[str, str, str, str], ...] = (
    (
        "LangGraph orchestration basics",
        "agents",
        "LangGraph models multi-step workflows as explicit stateful graphs.",
        "LangGraph lets teams orchestrate planner, tool, retry, and evaluator nodes with durable state and conditional routing.",
    ),
    (
        "FastAPI production deployment",
        "api",
        "FastAPI works well for typed request validation and health endpoints.",
        "Production FastAPI services usually pair request models, dependency injection, structured logging, and ASGI deployment with Uvicorn or Gunicorn.",
    ),
    (
        "SQLite as a lightweight knowledge store",
        "database",
        "SQLite is a practical local retrieval backend for prototypes and internal tooling.",
        "SQLite offers a compact embedded database for metadata, documents, and local retrieval patterns without operating a separate database service.",
    ),
    (
        "Agent reliability patterns",
        "reliability",
        "Retries, bounded plans, and graceful fallback are key agent reliability controls.",
        "A production agent should keep explicit retry counters, capture errors in state, and degrade gracefully when a tool repeatedly fails.",
    ),
    (
        "Tooling design for research assistants",
        "tools",
        "Research assistants often combine web search, internal retrieval, and deterministic calculations.",
        "Combining external search, internal databases, and calculator tools helps an agent answer questions that need current facts, private knowledge, and numeric reasoning.",
    ),
)


def seed_database(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS research_documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                category TEXT NOT NULL,
                summary TEXT NOT NULL,
                content TEXT NOT NULL
            )
            """
        )
        count = connection.execute("SELECT COUNT(*) FROM research_documents").fetchone()[0]
        if count == 0:
            connection.executemany(
                """
                INSERT INTO research_documents (title, category, summary, content)
                VALUES (?, ?, ?, ?)
                """,
                SAMPLE_DOCUMENTS,
            )
        connection.commit()


def fetch_documents(db_path: Path, terms: Iterable[str], limit: int = 5) -> list[dict]:
    cleaned = [term.strip().lower() for term in terms if term.strip()]
    if not cleaned:
        cleaned = ["agent"]

    clauses = []
    params = []
    for term in cleaned:
        like_term = f"%{term}%"
        clauses.append("(LOWER(title) LIKE ? OR LOWER(summary) LIKE ? OR LOWER(content) LIKE ? OR LOWER(category) LIKE ?)")
        params.extend([like_term, like_term, like_term, like_term])
    params.append(limit)

    query = (
        "SELECT id, title, category, summary, content FROM research_documents "
        f"WHERE {' OR '.join(clauses)} LIMIT ?"
    )
    with sqlite3.connect(db_path) as connection:
        cursor = connection.execute(query, params)
        rows = cursor.fetchall()
    return [
        {
            "id": row[0],
            "title": row[1],
            "category": row[2],
            "summary": row[3],
            "content": row[4],
        }
        for row in rows
    ]

