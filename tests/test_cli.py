"""Unit tests for the CLI (pipeline and store mocked)."""

from unittest.mock import Mock

from typer.testing import CliRunner

import ontology.cli as cli
from ontology.adapters.graph import GraphStats
from ontology.ingest.pipeline import IngestReport

runner = CliRunner()


def test_ingest_command_reports_counts(monkeypatch, tmp_path):
    report = IngestReport(files=1, chunks=3, entities=2, triples_accepted=2)
    monkeypatch.setattr(
        cli, "IngestPipeline", lambda settings: Mock(ingest_path=lambda path: report)
    )
    result = runner.invoke(cli.app, ["ingest", str(tmp_path)])
    assert result.exit_code == 0
    assert "3 chunks" in result.stdout
    assert "2 triples accepted" in result.stdout


def test_stats_command_prints_counts(monkeypatch):
    store = Mock()
    store.stats.return_value = GraphStats(
        node_count=3, edge_count=2, nodes_by_type={"service": 2, "team": 1}
    )
    monkeypatch.setattr(cli, "FalkorGraphStore", lambda settings: store)
    result = runner.invoke(cli.app, ["stats"])
    assert result.exit_code == 0
    assert "nodes: 3, edges: 2" in result.stdout
    assert "service: 2" in result.stdout
