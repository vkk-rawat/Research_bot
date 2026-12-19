# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

LangGraph research agent behind a FastAPI app (`app/main.py`) and a Typer CLI (`app/cli.py`). With no API keys it runs fully offline: `HeuristicResearchLLM` (keyword/regex rules) and `MockSearchProvider` stand in for OpenAI/Azure and SerpAPI.

## Environment

- Don't use or rebuild the committed `.venv/`. It's a bare Python 3.9 venv (pip/setuptools only) whose base interpreter is gone, and it's tracked in git (~1,350 files). Make a venv outside the repo instead:
  `uv venv --python 3.11 <venv>` then `uv pip install --python <venv>/Scripts/python.exe -r requirements.txt "click<8.2"`
- `requirements.txt` is missing a needed `click<8.2` pin. With newer click, typer 0.15.2 crashes on `--help` (`TypeError: ... make_metavar()`) and stops rejecting a missing `QUERY`.
- Verified on Python 3.11. Python 3.14 breaks the calculator, because `ast.Num` was removed.
- On this machine bare `python` is the Microsoft Store stub, `py -3.11` is Anaconda's base env, and Git Bash's `pytest` is MSYS2's. None of them has the deps. Call `<venv>/Scripts/python.exe` explicitly; activation doesn't persist between shell calls.
- There is no `.gitignore`: `.venv/`, `*.pyc` and `research_assistant.db` are committed, and runs add untracked `__pycache__/` and `.pytest_cache/` (avoid them with `PYTHONDONTWRITEBYTECODE=1` and `pytest -p no:cacheprovider`). Stage files explicitly, never with `git add -A`.

## Commands

Run from the repo root, because `.env` and the default `DB_PATH` resolve against the CWD. Here `python` means the venv's interpreter. The `LangChainPendingDeprecationWarning` printed on every run is harmless.

```bash
python -m pytest                                    # full suite, offline; the only check (no lint/type/CI config)
python -m pytest tests/test_nodes.py::test_evaluator_appends_follow_up_step   # single test
python -m uvicorn app.main:app --reload             # GET /health, POST /research {"query": "..."}
python -m app.cli research "Explain how LangGraph manages retries" [--json]
```

## Configuration

`Settings` (`app/core/config.py`, template `.env.example`) reads env vars, which override `.env`. It is built once at startup, so a running server needs a restart to pick up `.env` changes (`--reload` only watches `*.py`).
- The real LLM runs only if the chosen `LLM_PROVIDER` (`openai`, the default, or `azure`, both exactly lowercase) has complete credentials: `OPENAI_API_KEY`, or all of `AZURE_OPENAI_API_KEY`/`_ENDPOINT`/`_DEPLOYMENT`.
- Real search runs only if `SERPAPI_API_KEY` is set.
- Otherwise the app silently uses the heuristic and the mock, and `/health` still reports the configured `llm_provider`. Answers shaped like "Research summary for: …" followed by "- tool: summary" lines come from `HeuristicResearchLLM.summarize`.
- Misspelled variable names are silently ignored.

## Architecture

**Wiring.** Both entry points run `Settings()` → `create_runtime()` (configures logging, creates/seeds the SQLite DB) → `build_graph(runtime)` → `run_query()`. `create_runtime`, `run_query` and the `AgentRuntime` container (settings, `llm`, `fallback_llm`, `ToolRegistry`) live in `app/core/runtime.py`; nodes live in `app/graph/nodes/`. Nodes are `node(state, runtime) -> partial dict`, and `build_graph` binds the runtime by closure, so it never enters graph state. The FastAPI endpoints are `async def` but run the synchronous graph, which blocks the event loop.

**Graph** (`app/graph/builder.py`):
```
planner → tool_selector → tool_execution → evaluator ─┬─ "continue" → tool_selector
                                                      ├─ "retry"    → retry ─┬─ "finalize" → final
                                                      │                      └─ else       → planner (replan)
                                                      └─ else       → final → END
```
- Routing reads the plain string `state["status"]`, and only after `evaluator` and `retry`. A typo silently takes the `else` branch. All other edges are unconditional, so a `"finalize"` from `tool_selector` or `tool_execution` routes nowhere.
- `build_graph` binds a `recursion_limit` to the compiled graph with `.with_config`, so it covers `run_query` and tests that call `graph.invoke` directly; a per-call config overrides it. It's computed from `MAX_PLAN_STEPS` and `MAX_RETRIES` to fit the longest run they allow (82 by default; LangGraph's own default is 25), assuming every `ResearchLLM.plan` returns at most `max_steps` drafts, which `planner_node` doesn't enforce. Changing the graph means recounting that longest run. `test_graph_completes_the_longest_run_the_settings_allow` only drives web_search steps that end by exhausting retries, so it catches a step or retry loop that outgrows the formula but not a node on another branch (the evaluator's finalize route, the follow-up path, a tool-specific edge). The limit reads `Settings`, not the state, so a state built with a larger `max_retries` than the settings can still raise `GraphRecursionError`.

**State** (`app/graph/state.py`).
- `ResearchState` is a `TypedDict` with no reducers, so returned keys overwrite. Return lists whole (`state["intermediate_steps"] + [step]`), as every node does.
- Keys that aren't declared are silently dropped. A new field must be added to both `ResearchState` and `create_initial_state`: nodes index `state[...]` directly, so a missing initial value raises `KeyError`.
- `tool_results` logs every attempt, failures included, and step ids are positional (`step_{n}`) and reassigned on replan. Neither list position nor `step_id` reliably ties a result to a plan step across retries.
- `run_query` returns only `answer`, the plan step descriptions and `tools_used`; `intermediate_steps` stay internal.

**LLM layer** (`app/core/llm.py`). `ResearchLLM` defines `plan`, `select_tool`, `assess_completion` and `summarize`. `create_llm` picks one of two implementations: `LangChainResearchLLM` (OpenAI/Azure via `with_structured_output`) or `HeuristicResearchLLM`. Nodes catch any LLM exception and fall back to heuristic logic, but only `planner_node` logs it. A bad key, model or API version therefore never fails a request. The answer just looks heuristic (its plan starts with "Recover from the previous failure…"), and the only trace is one planner ERROR log per request. `app/core/models.py` holds the API schemas, the state values and the LLM's structured-output schemas (`PlanningResponse`, `ToolSelection`, `CompletionAssessment`, `FinalAnswerPayload`), so changing a field changes what the real LLM must return.

**Node behavior that spans files**
- *Tool choice* (`app/graph/nodes/tool_selector.py`): if a step's `tool_hint` names a registered tool, the hint picks the tool. `runtime.llm.select_tool` runs only when the hint is missing or unknown. A hinted tool gets the raw query, except the calculator: `_extract_math_expression` (`app/core/llm.py`) picks the longest run of numbers, `+-*/^`, parentheses and calculator function calls (`sqrt(`) in the query plus step text that contains a digit, and the calculator gets it if it also contains an operator. Otherwise it gets the raw query, which parses only when the whole query is an expression: `sqrt(16)` and `7 % 3` work, but `What is sqrt(16)?` and `What is 7 % 3?` fail (a lone call has no operator, and `%` is never extracted). Offline plans always carry hints, so `HeuristicResearchLLM.plan` decides which tools run. Its `select_tool`, a diverged near-copy of `_heuristic_selection`, is never called.
- *Evaluator*: an error routes to `retry`. Otherwise the evaluator advances `current_step` while planned steps remain. `assess_completion` runs only after the last step and may append a follow-up step, up to `MAX_PLAN_STEPS`.
- *Retries* replan instead of re-running the failed step: `planner` keeps `plan[:current_step]` and regenerates the rest, and the heuristic planner puts "Recover from the previous failure…" first. `MAX_RETRIES` counts consecutive failures, because any successful tool run resets `retry_count`. Once the limit is exceeded, `retry` writes a partial-result message to `final_answer` and routes to `final`.
- *Final*: `final_node` always calls `summarize`, passing the mock-search note, `state["error"]` and any existing `final_answer` as `fallback_reason`. A `summarize` that ignores `fallback_reason` loses the retry-exhausted message, which the graceful-fallback test checks for.
- *Errors*: tool exception text flows verbatim into `ToolResult.summary`, `state["error"]`, the logs, the answer and, with a real LLM, the prompts. For a failed SerpAPI request, that text includes the URL with the `api_key`.

**Tools** (`app/tools/`). Tools subclass `BaseResearchTool` (`run(str) -> dict`) and are registered in `create_runtime`. A new tool also needs:
- Its name in the `ToolSelection.tool_name` `Literal` (`app/core/models.py`). If it's missing, a step hinting the tool raises `ValidationError` out of `graph.invoke`, because that `ToolSelection` is built outside the selector's try/except. Without a hint the tool is silently never chosen.
- A branch in `_summarize_tool_output` (`app/graph/nodes/tool_execution.py`). Unknown tools silently get the web-search formatter ("Web search returned no hits.").
- An entry in the `LangChainResearchLLM._tool_prompt` text, plus a hint in `HeuristicResearchLLM.plan` if it should run offline.
- Input parsing that copes with the raw query, which is what a hinted tool receives (see *Tool choice*).

The `database` tool runs a parameterized `LIKE` search on the first five words of three or more letters in its input, stopwords included. It never runs LLM-written SQL. `seed_database` seeds only an empty table, so edits to `SAMPLE_DOCUMENTS` don't reach an existing DB, including the committed one, until that DB is deleted.

**CLI.** The empty `@cli.callback()` is load-bearing: without it, Typer collapses the single command and `research` stops being a subcommand. `--json` prints `json.dumps(response.model_dump())` instead of using FastAPI's `response_model` serialization, so adding a non-JSON field (e.g. a `datetime`) to `ResearchResponse` requires `model_dump(mode="json")`.

## Tests

All tests run offline. The graph, node, API and CLI tests use the doubles in `tests/conftest.py`, and the tool tests use the real tools.
- `FakeLLM` returns scripted plans, selections and assessments in order, repeating the last one. Its `selections` matter only for steps without a registered `tool_hint`. Its `summarize` appends `fallback_reason` (e.g. the mock-search note), so assert answers with `startswith`.
- `ExplodingLLM` always raises. `StaticTool(name, payload)` returns a fixed payload. `FlakyTool(n)` is named `web_search` and fails n times.
- `build_test_runtime(settings, llm, tools)` builds `AgentRuntime` directly, and only the tools you pass are registered. The end-to-end pattern is `build_graph(runtime).invoke(create_initial_state(query))`, as in `test_graph_integration.py`.
- API and CLI tests monkeypatch `create_runtime` and `build_graph` as names in `app.main`/`app.cli`. API tests must enter the same `create_app()` instance with `with TestClient(app)` so `lifespan` runs.
- The `settings` fixture's `Settings(...)` reads every field it doesn't pass from env/`.env`, and so does the real `Settings()` that the API and CLI still build. A bad env var or `.env` value can therefore fail every graph, node, API and CLI test. The tool tests are unaffected.

## Conventions

- Annotations that are evaluated at runtime (pydantic models, `ResearchState`, FastAPI/Typer signatures) use `Optional`/`List`/`Dict`, not `X | None`. The project was built on Python 3.9, and tests on 3.11 won't catch a violation.
- The README's "Implementation Notes" and example response are partly wrong (tool-selection order, example output). Trust the code.
