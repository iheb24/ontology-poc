"""Three-document provider compatibility spike; never a benchmark entry point."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

import redis
from graphrag_sdk import (
    ConnectionConfig,
    ExactMatchResolution,
    GraphExtraction,
    GraphRAG,
    LLMJudge,
)
from graphrag_sdk.ingestion.loaders.text_loader import TextLoader

from eval.run_eval import load_dataset
from ontology.adapters.llm import OpenAICompatibleLLM
from ontology.config import Settings
from ontology.ingest.extractor import FactExtractor
from ontology.ingest.loader import load_document, source_uri_for
from ontology.sdk_comparison.chunking import (
    GraphChunkRow,
    build_evidence_map,
    controlled_chunker,
    manifest_sha256,
    original_chunks,
)
from ontology.sdk_comparison.model_tracks import (
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL,
    ModelTrack,
    Role,
    get_track,
    new_run_id,
    sdk_graph_name,
)
from ontology.sdk_comparison.providers import (
    FastEmbedSDKAdapter,
    GeminiOriginalLLM,
    QWEN_REASONING_OFF,
    QwenSDKLLM,
    TrackedLiteLLM,
    redact_text,
)
from ontology.sdk_comparison.judges import SpellingJudge
from ontology.sdk_comparison.schema import sdk_ontology_version

SPIKE_DOCUMENTS = (
    "corpus/adr-001-session-cache.md",
    "corpus/adr-002-session-cache-fallback.md",
    "corpus/service-checkout.md",
)
SPIKE_QUESTIONS = ("sh-03", "mh-08", "oos-01")


@dataclass
class SpikeProviders:
    extraction: Any
    query: Any
    judge: Any
    summary: Any
    original: Any
    embedder: FastEmbedSDKAdapter

    @property
    def llms(self) -> list[Any]:
        return [self.extraction, self.query, self.judge, self.summary]


def build_spike_providers(settings: Settings, track: ModelTrack) -> SpikeProviders:
    if track is ModelTrack.LOCAL_QWEN:
        settings = settings.model_copy(update={"llm_model": get_track(track).api_model})
        original = OpenAICompatibleLLM(
            settings,
            answer_temperature=0.0,
            answer_max_tokens=2048,
            extra_body=QWEN_REASONING_OFF,
        )
        extraction = QwenSDKLLM(settings, role=Role.EXTRACTION)
        query = QwenSDKLLM(settings, role=Role.QUERY_KEYWORD)
        judge = QwenSDKLLM(settings, role=Role.DEDUP_JUDGE)
        summary = QwenSDKLLM(settings, role=Role.DESCRIPTION_SUMMARY)
    else:
        original = GeminiOriginalLLM(settings, role=Role.EXTRACTION)
        extraction = TrackedLiteLLM(settings, role=Role.EXTRACTION)
        query = TrackedLiteLLM(settings, role=Role.QUERY_KEYWORD)
        judge = TrackedLiteLLM(settings, role=Role.DEDUP_JUDGE)
        summary = TrackedLiteLLM(settings, role=Role.DESCRIPTION_SUMMARY)
    return SpikeProviders(
        extraction=extraction,
        query=query,
        judge=judge,
        summary=summary,
        original=original,
        embedder=FastEmbedSDKAdapter(),
    )


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, sort_keys=True, default=str) + "\n" for row in rows))


def _server_metadata(settings: Settings) -> dict[str, Any]:
    client = redis.Redis(
        host=settings.falkordb_host,
        port=settings.falkordb_port,
        password=settings.falkordb_password or None,
        socket_timeout=5,
        socket_connect_timeout=5,
        decode_responses=True,
    )
    try:
        info = client.info()
        modules = client.execute_command("MODULE", "LIST")
        graph_module = next(module for module in modules if module["name"] == "graph")
        numeric_version = int(graph_module["ver"])
        falkordb_version = (
            f"{numeric_version // 10000}."
            f"{(numeric_version // 100) % 100}.{numeric_version % 100}"
        )
        return {
            "falkordb_version": falkordb_version,
            "falkordb_numeric_version": numeric_version,
            "redis_version": info.get("redis_version"),
        }
    finally:
        client.close()


def _git_metadata() -> dict[str, Any]:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    return {"commit": commit, "dirty": dirty}


def _model_dump(value: Any) -> Any:
    return value.model_dump(mode="json") if value is not None else None


def _usage(providers: SpikeProviders) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    events = []
    summaries = {}
    for name, llm in zip(
        ("extraction", "query_keyword", "dedup_judge", "description_summary"), providers.llms
    ):
        events.extend(event.model_dump(mode="json") for event in llm.ledger.events)
        summaries[name] = llm.ledger.snapshot()
    summaries["original_extraction"] = providers.original.stats.model_dump(mode="json")
    if hasattr(providers.original, "ledger"):
        events.extend(event.model_dump(mode="json") for event in providers.original.ledger.events)
        summaries["original_extraction_provider"] = providers.original.ledger.snapshot()
    return events, summaries


def _merge_health(rows: list[list[Any]]) -> dict[str, Any]:
    groups = (
        {"Search", "Search Index", "Search Indexer"},
        {"Session Cache", "Sessions Redis"},
        {"Fraud", "Fraud Scorer"},
        {"ADR-001", "ADR-002"},
        {"INC-001", "INC-010"},
    )
    flags = []
    for row in rows:
        aliases = row[3] or []
        if isinstance(aliases, str):
            aliases = [aliases]
        surfaces = {row[2], *aliases}
        for names in groups:
            matched = sorted(names & surfaces)
            if len(matched) >= 2:
                flags.append(
                    {
                        "entity_id": row[0],
                        "matched_names": matched,
                        "review_status": "potential_false_merge_unreviewed",
                    }
                )
    return {"status": "checked", "hard_negative_flags": flags}


def _health(report: dict[str, Any], usage: dict[str, Any]) -> dict[str, bool]:
    ingestion_results = report["ingestion"]["results"]
    extraction_reports = [
        result["metadata"].get("extraction", {})
        for result in ingestion_results
        if "metadata" in result
    ]
    finalize = report["ingestion"]["finalize"]
    queries = report["queries"]
    return {
        "original_structured_extraction": report["original_extraction"]["status"] == "passed",
        "three_documents": len(ingestion_results) == 3 and not report["ingestion"]["errors"],
        "twelve_chunks": sum(result.get("chunks_indexed", 0) for result in ingestion_results) == 12,
        "no_extraction_or_write_failures": bool(ingestion_results)
        and all(
            not item.get("failed_chunks")
            and not item.get("relation_failed_chunks")
            and not item.get("chunks_skipped")
            and not result["metadata"].get("incomplete_writes")
            for result, item in zip(ingestion_results, extraction_reports, strict=True)
        ),
        "finalize_complete": bool(finalize)
        and finalize["dedup_pending"] == 0
        and not finalize["dedup_unresolved"]
        and not finalize["description_summary_failures"]
        and not finalize["judge_stats"].get("llm_failed", 0),
        "indexes_ready": bool(finalize)
        and len(finalize["indexes"]) == 6
        and all(finalize["indexes"].values()),
        "evidence_mapping": report["evidence_map"]["status"] == "validated",
        "hard_negatives_separate": report["merge_health"]["status"] == "checked"
        and not report["merge_health"]["hard_negative_flags"],
        "retrieval": len(queries) == len(SPIKE_QUESTIONS)
        and all(not query.get("error") for query in queries)
        and all(query["mapped_chunks"] for query in queries if query["question_id"] != "oos-01"),
        "query_provider_calls_clean": usage["query_keyword"]["failures"] == 0,
        "usage_available": all(
            usage[role]["operations"] > 0 and usage[role]["usage_missing"] == 0
            for role in ("extraction", "query_keyword")
        ),
    }


async def run_spike(
    settings: Settings,
    track: ModelTrack,
    run_id: str | None = None,
    *,
    ontology_version: str = "v1",
    judge_mode: str = "llm",
) -> dict[str, Any]:
    config = get_track(track)
    run_id = run_id or new_run_id()
    purpose_parts = ["spike"]
    if ontology_version != "v1":
        purpose_parts.append(f"ontology_{ontology_version}")
    if judge_mode != "llm":
        purpose_parts.append(judge_mode)
    purpose = "_".join(purpose_parts)
    graph_name = sdk_graph_name(track, run_id, purpose=purpose)
    report_dir = Path("eval/reports") / f"sdk-{track.value}-spike-{run_id}"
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
    report: dict[str, Any] = {
        "schema_version": 1,
        "run_id": run_id,
        "track": track.value,
        "provider": config.provider,
        "model": config.api_model,
        "sdk_model": config.sdk_model,
        "ontology_version": ontology_version,
        "judge_mode": judge_mode,
        "sdk_version": version("graphrag-sdk"),
        "litellm_version": version("litellm") if track is ModelTrack.API_GEMINI_FLASH else None,
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "graph_name": graph_name,
        "ontology_graph_name": f"{graph_name}__ontology",
        "not_a_benchmark": True,
        "documents": list(SPIKE_DOCUMENTS),
        "question_ids": list(SPIKE_QUESTIONS),
        "controlled_chunk_count": len(original),
        "controlled_manifest_sha256": manifest_sha256(original),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "original_extraction": {"status": "not_run"},
        "ingestion": {"results": [], "errors": [], "finalize": None},
        "evidence_map": {"status": "not_run", "entries": []},
        "merge_health": {"status": "not_run", "hard_negative_flags": []},
        "queries": [],
        "errors": [],
    }
    manifest = {
        "git": _git_metadata(),
        "python": os.sys.version,
        "server": _server_metadata(settings),
        "configured_server_image": "falkordb/falkordb:6.2.1",
        "article_commit": "4fc090e527d8d8552f25c4f19bc3d96177c2d6d9",
        "report_dir": str(report_dir),
    }
    report["environment"] = manifest
    _write_json(report_dir / "manifest.json", manifest)

    providers = build_spike_providers(settings, track)
    secrets = [settings.openai_api_key]
    if settings.gemini_api_key is not None:
        secrets.append(settings.gemini_api_key.get_secret_value())
    connection = ConnectionConfig(
        host=settings.falkordb_host,
        port=settings.falkordb_port,
        password=settings.falkordb_password or None,
        graph_name=graph_name,
    )
    rag = GraphRAG(
        connection=connection,
        llm=providers.query,
        embedder=providers.embedder,
        ontology=sdk_ontology_version(ontology_version),
        embedding_dimension=EMBEDDING_DIMENSION,
        enable_cypher=False,
    )
    try:
        try:
            outcome = FactExtractor(providers.original).extract_chunk(original[0].chunk)
            report["original_extraction"] = {
                "status": "passed",
                "result": _model_dump(outcome),
            }
        except Exception as exc:
            report["original_extraction"] = {
                "status": "failed",
                "error": redact_text(f"{type(exc).__name__}: {exc}", secrets),
            }

        async with rag:
            for source in SPIKE_DOCUMENTS:
                try:
                    result = await rag.ingest(
                        source,
                        document_id=source,
                        loader=TextLoader(),
                        chunker=controlled_chunker(source),
                        extractor=GraphExtraction(
                            llm=providers.extraction,
                            max_concurrency=config.max_concurrency,
                        ),
                        resolver=ExactMatchResolution(),
                        auto=False,
                        planner=None,
                        max_concurrency=1,
                    )
                    report["ingestion"]["results"].append(_model_dump(result))
                    _write_json(report_dir / "ingestion.json", report["ingestion"])
                except Exception as exc:
                    report["ingestion"]["errors"].append(
                        {
                            "document": source,
                            "error": redact_text(f"{type(exc).__name__}: {exc}", secrets),
                        }
                    )

            query_llm = rag.llm
            rag.llm = providers.summary
            if judge_mode == "exact":
                judge = SpellingJudge()
            elif judge_mode == "llm":
                judge = LLMJudge(
                    providers.judge,
                    max_concurrency=config.max_concurrency,
                    min_output_tokens=4096,
                )
            else:
                raise ValueError(f"unknown judge mode: {judge_mode}")
            try:
                finalized = await rag.finalize(
                    judge=judge,
                    dedup_all=False,
                    name_chunks=True,
                )
                report["ingestion"]["finalize"] = _model_dump(finalized)
            except Exception as exc:
                report["ingestion"]["errors"].append(
                    {
                        "stage": "finalize",
                        "error": redact_text(f"{type(exc).__name__}: {exc}", secrets),
                    }
                )
            finally:
                rag.llm = query_llm
            _write_json(report_dir / "ingestion.json", report["ingestion"])

            try:
                result = await rag.query(
                    "MATCH (d:Document)-[:PART_OF]->(c:Chunk) "
                    "RETURN d.path, c.index, c.id, c.text ORDER BY d.path, c.index"
                )
                rows = [
                    GraphChunkRow(document_path=row[0], index=row[1], sdk_id=row[2], text=row[3])
                    for row in result
                ]
                evidence = build_evidence_map(original, rows, expected_labels=expected_labels)
                sdk_by_label = {
                    row.document_path + "#" + str(row.index): row.sdk_id for row in rows
                }
                entries = [
                    {
                        "label": record.label,
                        "original_id": record.original_id,
                        "sdk_id": sdk_by_label[record.label],
                        "text_sha256": record.text_sha256,
                    }
                    for record in original
                ]
                report["evidence_map"] = {"status": "validated", "entries": entries}
                entity_rows = await rag.query(
                    "MATCH (e:__Entity__) "
                    "RETURN e.id, labels(e), e.name, e.aliases ORDER BY e.id"
                )
                report["merge_health"] = _merge_health(entity_rows)

                for question_id in SPIKE_QUESTIONS:
                    query_row: dict[str, Any] = {"question_id": question_id, "mapped_chunks": []}
                    try:
                        retrieved = await rag.retrieve(questions[question_id].query)
                        chunks = retrieved.metadata.get("provenance", {}).get("chunks", [])
                        mapped = evidence.map_ordered(chunk["id"] for chunk in chunks)
                        query_row["mapped_chunks"] = [
                            {
                                "sdk_id": chunk["id"],
                                "label": record.label,
                                "document_path": chunk["document_path"],
                            }
                            for chunk, record in zip(chunks, mapped, strict=True)
                        ]
                        query_row["sections"] = [
                            item.metadata.get("section") for item in retrieved.items
                        ]
                    except Exception as exc:
                        query_row["error"] = redact_text(f"{type(exc).__name__}: {exc}", secrets)
                    report["queries"].append(query_row)
                    _write_jsonl(report_dir / "queries.jsonl", report["queries"])
            except Exception as exc:
                report["evidence_map"]["status"] = "failed"
                report["evidence_map"]["error"] = redact_text(
                    f"{type(exc).__name__}: {exc}", secrets
                )
    except Exception as exc:
        report["errors"].append(redact_text(f"{type(exc).__name__}: {exc}", secrets))

    events, usage = _usage(providers)
    report["usage_summary"] = usage
    report["checks"] = _health(report, usage)
    report["status"] = "go" if all(report["checks"].values()) else "no_go"
    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    _write_json(report_dir / "ingestion.json", report["ingestion"])
    _write_json(report_dir / "evidence_map.json", report["evidence_map"])
    _write_jsonl(report_dir / "queries.jsonl", report["queries"])
    _write_jsonl(report_dir / "usage.jsonl", events)
    _write_json(report_dir / "report.json", report)
    lines = [
        f"# Three-document compatibility spike: {track.value}",
        "",
        "This is a compatibility result, not a benchmark result.",
        "",
        f"- Status: **{report['status'].upper()}**",
        f"- Model: {config.api_model}",
        f"- Graph: {graph_name}",
        f"- Documents/chunks: {len(SPIKE_DOCUMENTS)}/{len(original)}",
        "",
        "| Check | Result |",
        "| --- | --- |",
        *(
            f"| {name} | {'PASS' if passed else 'FAIL'} |"
            for name, passed in report["checks"].items()
        ),
        "",
    ]
    (report_dir / "report.md").write_text("\n".join(lines))
    return {
        "status": report["status"],
        "checks": report["checks"],
        "report_dir": str(report_dir),
        "graph_name": graph_name,
    }
