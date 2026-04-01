# Agentic Research Assistant

Production-ready multi-step research assistant built with LangGraph, FastAPI, and Python. The system plans a query, selects tools, executes them through a graph workflow, retries failed steps, and returns a structured response.

## Features

- LangGraph `StateGraph` workflow with required planner, selector, executor, evaluator, retry, and final nodes
- Typed state management for plans, tool results, intermediate steps, retries, and final answers
- Modular tool layer:
  - `web_search` with pluggable provider and mock fallback
  - `database` backed by seeded SQLite content
  - `calculator` with safe AST-based expression evaluation
- OpenAI and Azure OpenAI support through environment-based configuration
- FastAPI API with `/research` and `/health`
- Structured logging and a simple CLI
- Test coverage for tools, nodes, graph behavior, API, and CLI

## Project Structure

```text
agentic-research/
  app/
    main.py
    cli.py
    core/
    db/
    graph/
      builder.py
      state.py
      nodes/
    tools/
  tests/
  requirements.txt
  .env.example
  README.md
```

## Setup

### 1. Create a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Copy `.env.example` to `.env` and set the values you need.

Important settings:

- `LLM_PROVIDER=openai|azure`
- `OPENAI_API_KEY`
- `OPENAI_MODEL`
- `AZURE_OPENAI_API_KEY`
- `AZURE_OPENAI_ENDPOINT`
- `AZURE_OPENAI_DEPLOYMENT`
- `AZURE_OPENAI_API_VERSION`
- `SERPAPI_API_KEY` optional
- `DB_PATH`
- `LOG_LEVEL`

If no OpenAI or Azure credentials are present, the app falls back to a deterministic heuristic LLM implementation so local development and tests still work end-to-end.

## Running the API

```bash
uvicorn app.main:app --reload
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Research request:

```bash
curl -X POST http://127.0.0.1:8000/research \
  -H "Content-Type: application/json" \
  -d "{\"query\": \"Build a production-ready LangGraph research assistant\"}"
```

Example response:

```json
{
  "answer": "Research summary for: Build a production-ready LangGraph research assistant\n- web_search: Web search via mock returned 1 hit(s): LangGraph multi-step orchestration guide",
  "steps": [
    "Search the web for current context and supporting information.",
    "Synthesize the collected evidence into a structured response."
  ],
  "tools_used": [
    "web_search"
  ]
}
```

## Running the CLI

```bash
python -m app.cli research "Explain how LangGraph manages retries"
```

JSON output:

```bash
python -m app.cli research "Explain how LangGraph manages retries" --json
```

## Running Tests

```bash
pytest
```

## Implementation Notes

- The planner generates an ordered plan and replans remaining work after retries.
- The tool selector uses deterministic overrides for obvious math and internal-data cases, then falls back to the LLM when needed.
- The evaluator decides whether to continue, retry, or finalize. If the plan ends but the evidence is insufficient, it can append a focused follow-up step.
- Tool failures are captured in state, retried up to two times, and then summarized with a graceful fallback response.
- The SQLite tool only performs controlled keyword retrieval. It does not execute arbitrary LLM-generated SQL.
