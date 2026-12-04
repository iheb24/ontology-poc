"""ontology CLI."""

from pathlib import Path

import typer

from ontology.adapters.graph import FalkorGraphStore
from ontology.config import get_settings
from ontology.ingest.pipeline import IngestPipeline

app = typer.Typer(help="ontology — ontology-driven GraphRAG PoC", no_args_is_help=True)


@app.command()
def ingest(
    path: Path = typer.Argument(..., exists=True, help="File or directory of documents"),
) -> None:
    """Ingest documents: chunk, extract facts, write graph + vectors.

    Idempotent: re-ingesting a document first deletes its previous edges
    and chunks.
    """
    report = IngestPipeline(get_settings()).ingest_path(path)
    typer.echo(
        f"ingested {report.files} file(s): {report.chunks} chunks, "
        f"{report.entities} entities, {report.triples_accepted} triples accepted "
        f"({report.triples_rejected} rejected, {report.triples_deduplicated} deduplicated, "
        f"{report.extraction_failures} extraction failures)"
    )


@app.command()
def stats() -> None:
    """Show graph statistics (node/edge counts, nodes by type)."""
    graph_stats = FalkorGraphStore(get_settings()).stats()
    typer.echo(f"nodes: {graph_stats.node_count}, edges: {graph_stats.edge_count}")
    for entity_type, count in sorted(graph_stats.nodes_by_type.items()):
        typer.echo(f"  {entity_type}: {count}")


@app.command()
def serve(
    host: str | None = typer.Option(None, help="Bind host (default: API_HOST or 127.0.0.1)"),
    port: int | None = typer.Option(None, help="Bind port (default: API_PORT or 8080)"),
) -> None:
    """Run the retrieval API."""
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "ontology.routes.app:create_app",
        factory=True,
        host=host or settings.api_host,
        port=port or settings.api_port,
    )
