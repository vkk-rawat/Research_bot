from __future__ import annotations

import json

import typer

from app.core.config import Settings
from app.core.runtime import create_runtime, run_query
from app.graph.builder import build_graph


cli = typer.Typer(help="CLI for the Agentic Research Assistant.")


@cli.callback()
def main() -> None:
    """Expose a subcommand-based CLI."""


@cli.command()
def research(query: str, as_json: bool = typer.Option(False, "--json", help="Render the response as JSON.")) -> None:
    """Run the graph-based research assistant from the terminal."""
    runtime = create_runtime(Settings())
    graph = build_graph(runtime)
    response = run_query(graph=graph, runtime=runtime, query=query)
    if as_json:
        typer.echo(json.dumps(response.model_dump(), indent=2))
        return
    typer.echo(response.answer)
    typer.echo("")
    typer.echo("Plan:")
    for step in response.steps:
        typer.echo(f"- {step}")
    typer.echo(f"Tools used: {', '.join(response.tools_used) if response.tools_used else 'none'}")


if __name__ == "__main__":
    cli()
