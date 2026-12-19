"""Validate evidence mapping and retrieval on an existing three-document spike graph."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from graphrag_sdk import ConnectionConfig, GraphRAG

from eval.run_eval import load_dataset
from ontology.config import get_settings
from ontology.ingest.loader import load_document, source_uri_for
from ontology.sdk_comparison.chunking import (
    GraphChunkRow,
    build_evidence_map,
    original_chunks,
)
from ontology.sdk_comparison.model_tracks import (
    EMBEDDING_DIMENSION,
    ModelTrack,
    get_track,
    new_run_id,
    sdk_graph_name,
)
from ontology.sdk_comparison.schema import build_sdk_ontology
from ontology.sdk_comparison.spike import (
    SPIKE_DOCUMENTS,
    SPIKE_QUESTIONS,
    _git_metadata,
    _server_metadata,
    _write_json,
    _write_jsonl,
    build_spike_providers,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


async def validate(settings, track: ModelTrack, source_run_id: str) -> dict:
    run_id = new_run_id()
    graph_name = sdk_graph_name(track, source_run_id, purpose="spike")
    source_dir = Path("eval/reports") / f"sdk-{track.value}-spike-{source_run_id}"
    source_report = json.loads((source_dir / "report.json").read_text())
    report_dir = Path("eval/reports") / f"sdk-{track.value}-evidence-validation-{run_id}"
    report_dir.mkdir(parents=True, exist_ok=False)

    original = []
    for source in SPIKE_DOCUMENTS:
        path = Path(source)
        original.extend(original_chunks(load_document(path), source_uri_for(path)))
    questions = {
        question.id: question for question in load_dataset() if question.id in SPIKE_QUESTIONS
    }
    expected_labels = {
        label for question in questions.values() for label in question.expected_chunks
    }
    providers = build_spike_providers(settings, track)
    rag = GraphRAG(
        connection=ConnectionConfig(
            host=settings.falkordb_host,
            port=settings.falkordb_port,
            password=settings.falkordb_password or None,
            graph_name=graph_name,
        ),
        llm=providers.query,
        embedder=providers.embedder,
        ontology=build_sdk_ontology(),
        embedding_dimension=EMBEDDING_DIMENSION,
        enable_cypher=False,
    )
    report = {
        "schema_version": 1,
        "run_id": run_id,
        "source_run_id": source_run_id,
        "source_report_dir": str(source_dir),
        "track": track.value,
        "model": get_track(track).api_model,
        "graph_name": graph_name,
        "validation_only": True,
        "not_a_benchmark": True,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "environment": {"git": _git_metadata(), "server": _server_metadata(settings)},
        "evidence_map": {"status": "not_run", "entries": []},
        "queries": [],
        "errors": [],
    }
    async with rag:
        try:
            rows = await rag.query(
                "MATCH (d:Document)-[:PART_OF]->(c:Chunk) "
                "RETURN d.path, c.index, c.id, c.text ORDER BY d.path, c.index"
            )
            graph_rows = [
                GraphChunkRow(document_path=row[0], index=row[1], sdk_id=row[2], text=row[3])
                for row in rows
            ]
            evidence = build_evidence_map(original, graph_rows, expected_labels=expected_labels)
            sdk_by_label = {f"{row.document_path}#{row.index}": row.sdk_id for row in graph_rows}
            report["evidence_map"] = {
                "status": "validated",
                "entries": [
                    {
                        "label": record.label,
                        "original_id": record.original_id,
                        "sdk_id": sdk_by_label[record.label],
                        "text_sha256": record.text_sha256,
                    }
                    for record in original
                ],
            }
            for question_id in SPIKE_QUESTIONS:
                row = {"question_id": question_id, "mapped_chunks": []}
                try:
                    retrieved = await rag.retrieve(questions[question_id].query)
                    chunks = retrieved.metadata.get("provenance", {}).get("chunks", [])
                    mapped = evidence.map_ordered(chunk["id"] for chunk in chunks)
                    row["mapped_chunks"] = [
                        {
                            "sdk_id": chunk["id"],
                            "label": record.label,
                            "document_path": chunk["document_path"],
                        }
                        for chunk, record in zip(chunks, mapped, strict=True)
                    ]
                    row["sections"] = [item.metadata.get("section") for item in retrieved.items]
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"
                report["queries"].append(row)
        except Exception as exc:
            report["evidence_map"]["status"] = "failed"
            report["evidence_map"]["error"] = f"{type(exc).__name__}: {exc}"

    query_usage = providers.query.ledger.snapshot()
    checks = {
        "evidence_mapping": report["evidence_map"]["status"] == "validated",
        "retrieval": len(report["queries"]) == len(SPIKE_QUESTIONS)
        and all(not query.get("error") for query in report["queries"])
        and all(
            query["mapped_chunks"]
            for query in report["queries"]
            if query["question_id"] != "oos-01"
        ),
        "query_provider_calls_clean": query_usage["failures"] == 0,
        "usage_available": query_usage["operations"] == len(SPIKE_QUESTIONS)
        and query_usage["usage_missing"] == 0,
    }
    source_checks = {
        name: passed
        for name, passed in source_report["checks"].items()
        if name not in {"evidence_mapping", "retrieval"}
    }
    report["source_checks"] = source_checks
    report["validation_checks"] = checks
    report["status"] = "go" if all(source_checks.values()) and all(checks.values()) else "no_go"
    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    _write_json(report_dir / "manifest.json", report["environment"])
    _write_json(report_dir / "evidence_map.json", report["evidence_map"])
    _write_jsonl(report_dir / "queries.jsonl", report["queries"])
    _write_jsonl(
        report_dir / "usage.jsonl",
        [event.model_dump(mode="json") for event in providers.query.ledger.events],
    )
    _write_json(report_dir / "report.json", report)
    lines = [
        f"# Evidence validation for {source_run_id}",
        "",
        "Retrieval-only validation on the existing graph; no re-ingestion and no benchmark.",
        "",
        f"- Overall compatibility status: **{report['status'].upper()}**",
        f"- Source report: `{source_dir}`",
        f"- Graph: `{graph_name}`",
        "",
        "| Check | Result |",
        "| --- | --- |",
        *(
            f"| {name} | {'PASS' if passed else 'FAIL'} |"
            for name, passed in {**source_checks, **checks}.items()
        ),
        "",
    ]
    (report_dir / "report.md").write_text("\n".join(lines))
    return {"status": report["status"], "checks": checks, "report_dir": str(report_dir)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", required=True, choices=[track.value for track in ModelTrack])
    parser.add_argument("--source-run-id", required=True)
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    try:
        result = asyncio.run(validate(get_settings(), ModelTrack(args.track), args.source_run_id))
    except Exception as exc:
        print(json.dumps({"status": "no_go", "operator_error": f"{type(exc).__name__}: {exc}"}))
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "go" else 1


if __name__ == "__main__":
    raise SystemExit(main())
