"""Controlled original-vs-SDK direct matrix on the existing golden dataset."""

from __future__ import annotations

import hashlib
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any, Literal

from graphrag_sdk import (
    ConnectionConfig,
    ExactMatchResolution,
    FalkorDBConnection,
    GraphExtraction,
    GraphRAG,
    GraphStore,
    LLMJudge,
    MultiPathRetrieval,
    VectorStore,
)
from graphrag_sdk.ingestion.loaders.text_loader import TextLoader
from graphrag_sdk.storage.dedup_judges.base import DedupJudge

from eval.run_eval import (
    answer_fact_metrics,
    coverage_at_k,
    hit_at_k,
    load_dataset,
    reciprocal_rank,
)
from ontology.adapters.embeddings import FastEmbedEmbedder, build_reranker
from ontology.adapters.graph import FalkorGraphStore
from ontology.adapters.llm import OpenAICompatibleLLM
from ontology.adapters.vector import QdrantVectorStore
from ontology.config import Settings
from ontology.ingest.loader import iter_documents, source_uri_for
from ontology.ingest.pipeline import IngestPipeline
from ontology.models import ChatRequest, RetrievalMode, ScoredPassage, SearchRequest, SearchResponse
from ontology.retrieval.service import Retriever, answer_from_search
from ontology.sdk_comparison.answers import (
    EvidenceGate,
    GateDecision,
    calibration_row,
    gate_from_calibration,
    load_calibration,
    refusal_candidate,
    score_evidence,
    validate_calibration_questions,
)
from ontology.sdk_comparison.chunking import (
    GraphChunkRow,
    build_evidence_map,
    build_original_manifest,
    controlled_chunker,
    manifest_sha256,
)
from ontology.sdk_comparison.judges import OntologyNormalizedJudge, SpellingJudge
from ontology.sdk_comparison.model_tracks import (
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL,
    ModelTrack,
    PrimaryArm,
    Role,
    original_collection_name,
    original_graph_name,
    resolve_track,
    sdk_graph_name,
)
from ontology.sdk_comparison.providers import (
    FastEmbedSDKAdapter,
    GeminiOriginalLLM,
    QWEN_REASONING_OFF,
    QwenSDKLLM,
    TrackedLiteLLM,
)
from ontology.sdk_comparison.retrieval_fix import GraphBoostedMultiPathRetrieval
from ontology.sdk_comparison.schema import sdk_ontology_version
from ontology.sdk_comparison.spike import _git_metadata, _server_metadata, _write_json, _write_jsonl

ORIGINAL_ARMS = {
    PrimaryArm.ORIGINAL_HYBRID: RetrievalMode.HYBRID,
    PrimaryArm.ORIGINAL_GRAPH: RetrievalMode.ONTOLOGY_GRAPH,
}
SDK_ARMS = (PrimaryArm.SDK_MULTIPATH, PrimaryArm.SDK_PASSAGES)
ALL_ARMS = (*ORIGINAL_ARMS, *SDK_ARMS)


class PassageRouter:
    async def plan(self, query: str, ctx=None) -> set[str]:
        return {"chunks"}


class AuditingJudge(DedupJudge):
    def __init__(self, inner: DedupJudge) -> None:
        self.inner = inner
        self.events: list[dict[str, Any]] = []

    async def judge(self, sets, *, retry: bool = False):
        verdicts = await self.inner.judge(sets, retry=retry)
        self.events.append(
            {
                "retry": retry,
                "sets": [item.model_dump(mode="json") for item in sets],
                "verdicts": [item.model_dump(mode="json") if item else None for item in verdicts],
            }
        )
        return verdicts

    def usage(self) -> dict[str, int | str]:
        return self.inner.usage()


def usage_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    delta = {}
    for key in (
        "operations",
        "attempts",
        "retries",
        "failures",
        "usage_missing",
        "prompt_tokens",
        "completion_tokens",
        "reasoning_tokens",
        "cached_tokens",
        "reasoning_stripped",
    ):
        if key in before or key in after:
            delta[key] = (after.get(key) or 0) - (before.get(key) or 0)
    return delta


def original_usage_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    return {
        "operations": 1,
        "attempts": 1,
        "prompt_tokens": after["prompt_tokens"] - before["prompt_tokens"],
        "completion_tokens": after["completion_tokens"] - before["completion_tokens"],
    }


class DirectMatrix:
    def __init__(
        self,
        settings: Settings,
        track: ModelTrack,
        run_id: str,
        *,
        ontology_version: str = "v1",
        judge_mode: str = "llm",
        calibration_version: str = "v1",
        chunk_mode: Literal["prefixed", "raw"] = "prefixed",
        gate_mode: Literal["cosine_calibrated", "cross_encoder", "none"] = "cosine_calibrated",
        include_ablations: bool = False,
        max_concurrency: int | None = None,
    ) -> None:
        self.settings = settings
        self.track = track
        self.config = resolve_track(track, settings, max_concurrency=max_concurrency)
        self.run_id = run_id
        self.ontology_version = ontology_version
        self.judge_mode = judge_mode
        self.calibration_version = calibration_version
        self.chunk_mode = chunk_mode
        self.gate_mode = gate_mode
        self.include_ablations = include_ablations
        self.report_dir = Path("eval/reports") / f"sdk-{track.value}-primary-{run_id}"
        self.report_dir.mkdir(parents=True, exist_ok=False)
        self.original_graph = original_graph_name(track, run_id)
        self.original_collection = original_collection_name(track, run_id)
        purpose = "primary"
        if ontology_version != "v1" or judge_mode != "llm" or chunk_mode != "prefixed":
            purpose = f"primary_ontology_{ontology_version}_{judge_mode}_{chunk_mode}"
        self.sdk_graph = sdk_graph_name(track, run_id, purpose=purpose)
        self.questions = load_dataset()
        self.original = build_original_manifest(Path("corpus"))
        calibration_path = Path(f"eval/sdk_calibration_{calibration_version}.jsonl")
        if calibration_version == "v1":
            calibration_path = Path("eval/sdk_calibration.jsonl")
        self.calibration, self.calibration_sha256 = load_calibration(calibration_path)
        validate_calibration_questions(
            self.calibration,
            expected_answerable=12 if calibration_version == "v2" else 6,
            expected_unanswerable=12 if calibration_version == "v2" else 6,
        )
        self.rows: list[dict[str, Any]] = []
        self.ablation_rows: list[dict[str, Any]] = []
        self.errors: list[dict[str, Any]] = []
        self.gates = {}
        self.evidence = None
        self.judge = None
        self.report: dict[str, Any] = {
            "schema_version": 1,
            "run_id": run_id,
            "track": track.value,
            "provider": self.config.provider,
            "model": self.config.api_model,
            "sdk_model": self.config.sdk_model,
            "max_concurrency": self.config.max_concurrency,
            "ontology_version": self.ontology_version,
            "judge_mode": self.judge_mode,
            "calibration_version": self.calibration_version,
            "chunk_mode": self.chunk_mode,
            "gate_mode": self.gate_mode,
            "include_ablations": self.include_ablations,
            "embedding_model": EMBEDDING_MODEL,
            "embedding_dimension": EMBEDDING_DIMENSION,
            "article_commit": "4fc090e527d8d8552f25c4f19bc3d96177c2d6d9",
            "golden_sha256": hashlib.sha256(
                Path("eval/golden_dataset.jsonl").read_bytes()
            ).hexdigest(),
            "controlled_manifest_sha256": manifest_sha256(self.original),
            "calibration_sha256": self.calibration_sha256,
            "original_graph": self.original_graph,
            "original_collection": self.original_collection,
            "sdk_graph": self.sdk_graph,
            "sdk_ontology_graph": f"{self.sdk_graph}__ontology",
            "original_ingestion": None,
            "sdk_ingestion": None,
            "merge_audit": None,
            "calibration": {},
            "ablations": {},
            "errors": self.errors,
        }
        self.original_llm = self._original_llm(Role.EXTRACTION)
        self.shared_answer_llm = self._original_llm(Role.SHARED_ANSWER)
        self.sdk_llms = self._sdk_llms()
        self.embedder = FastEmbedEmbedder()
        self.sdk_embedder = FastEmbedSDKAdapter(self.embedder)
        original_settings = settings.model_copy(
            update={
                "llm_model": self.config.api_model,
                "falkordb_graph_name": self.original_graph,
                "qdrant_collection": self.original_collection,
            }
        )
        self.original_settings = original_settings
        graph = FalkorGraphStore(original_settings)
        vector = QdrantVectorStore(original_settings)
        self.original_pipeline = IngestPipeline(
            original_settings,
            llm=self.original_llm,
            graph=graph,
            vector=vector,
            embedder=self.embedder,
        )
        self.original_retriever = Retriever(
            original_settings,
            graph=graph,
            vector=vector,
            embedder=self.embedder,
            reranker=build_reranker(original_settings),
            llm=self.shared_answer_llm,
        )
        connection = ConnectionConfig(
            host=settings.falkordb_host,
            port=settings.falkordb_port,
            password=settings.falkordb_password or None,
            graph_name=self.sdk_graph,
        )
        self.connection = FalkorDBConnection(connection)
        self.rag = GraphRAG(
            connection=self.connection,
            llm=self.sdk_llms[Role.QUERY_KEYWORD],
            embedder=self.sdk_embedder,
            ontology=sdk_ontology_version(self.ontology_version),
            embedding_dimension=EMBEDDING_DIMENSION,
            enable_cypher=False,
        )
        self.passage_strategy = MultiPathRetrieval(
            graph_store=GraphStore(self.connection),
            vector_store=VectorStore(
                self.connection,
                embedder=self.sdk_embedder,
                embedding_dimension=EMBEDDING_DIMENSION,
            ),
            embedder=self.sdk_embedder,
            llm=self.sdk_llms[Role.QUERY_KEYWORD],
            chunk_top_k=20,
            max_entities=30,
            max_relationships=20,
            rel_top_k=15,
            enable_cypher=False,
            router=PassageRouter(),
        )
        _write_json(self.report_dir / "manifest.json", self._manifest())

    def _manifest(self) -> dict[str, Any]:
        return {
            "environment": {"git": _git_metadata(), "server": _server_metadata(self.settings)},
            "track": self.track.value,
            "provider": self.config.provider,
            "model": self.config.api_model,
            "sdk_version": version("graphrag-sdk"),
            "run_id": self.run_id,
            "not_publication_ready": True,
        }

    def _original_llm(self, role: Role):
        if self.track in {ModelTrack.LOCAL_QWEN, ModelTrack.LOCAL_OPENAI}:
            settings = self.settings.model_copy(update={"llm_model": self.config.api_model})
            extra_body = (
                QWEN_REASONING_OFF
                if self.settings.sdk_disable_qwen_thinking
                and "qwen3" in self.config.api_model.lower()
                else None
            )
            return OpenAICompatibleLLM(
                settings,
                answer_temperature=0.0,
                answer_max_tokens=2048 if role is Role.SHARED_ANSWER else None,
                extra_body=extra_body,
            )
        return GeminiOriginalLLM(self.settings, role=role, track_config=self.config)

    def _sdk_llms(self) -> dict[Role, Any]:
        roles = [
            Role.EXTRACTION,
            Role.QUERY_KEYWORD,
            Role.DEDUP_JUDGE,
            Role.DESCRIPTION_SUMMARY,
        ]
        if self.include_ablations:
            roles.append(Role.NATIVE_COMPLETION)
        if self.track in {ModelTrack.LOCAL_QWEN, ModelTrack.LOCAL_OPENAI}:
            return {
                role: QwenSDKLLM(
                    self.settings,
                    role=role,
                    track=self.track,
                    track_config=self.config,
                )
                for role in roles
            }
        return {
            role: TrackedLiteLLM(
                self.settings,
                role=role,
                track_config=self.config,
            )
            for role in roles
        }

    def ingest_original(self) -> None:
        result = self.original_pipeline.ingest_path(Path("corpus"))
        self.report["original_ingestion"] = {
            "result": result.model_dump(mode="json"),
            "usage": self.original_llm.stats.model_dump(mode="json"),
        }
        _write_json(self.report_dir / "ingestion-original.json", self.report["original_ingestion"])

    async def ingest_sdk(self) -> None:
        results = []
        errors = []
        before = await self._entity_snapshot()
        async with self.rag:
            for path in iter_documents(Path("corpus")):
                source = source_uri_for(path)
                try:
                    result = await self.rag.ingest(
                        source,
                        document_id=source,
                        loader=TextLoader(),
                        chunker=controlled_chunker(source, chunk_mode=self.chunk_mode),
                        extractor=GraphExtraction(
                            llm=self.sdk_llms[Role.EXTRACTION],
                            max_concurrency=self.config.max_concurrency,
                        ),
                        resolver=ExactMatchResolution(),
                        auto=False,
                        planner=None,
                        max_concurrency=1,
                    )
                    results.append(result.model_dump(mode="json"))
                except Exception as exc:
                    errors.append({"document": source, "error": f"{type(exc).__name__}: {exc}"})
                _write_json(
                    self.report_dir / "ingestion-sdk.json",
                    {"results": results, "errors": errors, "finalize": None},
                )
            query_llm = self.rag.llm
            self.rag.llm = self.sdk_llms[Role.DESCRIPTION_SUMMARY]
            if self.judge_mode == "exact":
                judge_implementation = SpellingJudge()
            elif self.judge_mode == "ontology_norm":
                judge_implementation = OntologyNormalizedJudge()
            elif self.judge_mode == "llm":
                judge_implementation = LLMJudge(
                    self.sdk_llms[Role.DEDUP_JUDGE],
                    max_concurrency=self.config.max_concurrency,
                    min_output_tokens=4096,
                )
            else:
                raise ValueError(f"unknown judge mode: {self.judge_mode}")
            self.judge = AuditingJudge(judge_implementation)
            try:
                finalized = await self.rag.finalize(
                    judge=self.judge,
                    dedup_all=False,
                    name_chunks=True,
                )
                finalize = finalized.model_dump(mode="json")
            except Exception as exc:
                finalize = None
                errors.append({"stage": "finalize", "error": f"{type(exc).__name__}: {exc}"})
            finally:
                self.rag.llm = query_llm
            self.report["sdk_ingestion"] = {
                "results": results,
                "errors": errors,
                "finalize": finalize,
            }
            after = await self._entity_snapshot()
            self.report["merge_audit"] = {
                "review_status": "pending",
                "before": before,
                "after": after,
                "judge_events": self.judge.events,
                "hard_negative_flags": self._hard_negative_flags(after),
            }
            _write_json(self.report_dir / "ingestion-sdk.json", self.report["sdk_ingestion"])
            _write_json(self.report_dir / "merge_audit.json", self.report["merge_audit"])
            rows = await self.rag.query(
                "MATCH (d:Document)-[:PART_OF]->(c:Chunk) "
                "RETURN d.path, c.index, c.id, c.text ORDER BY d.path, c.index"
            )
            graph_rows = [
                GraphChunkRow(document_path=row[0], index=row[1], sdk_id=row[2], text=row[3])
                for row in rows
            ]
            expected_labels = {
                label for question in self.questions for label in question.expected_chunks
            }
            self.evidence = build_evidence_map(
                self.original,
                graph_rows,
                expected_labels=expected_labels,
                chunk_mode=self.chunk_mode,
            )
            sdk_by_label = {f"{row.document_path}#{row.index}": row.sdk_id for row in graph_rows}
            entries = [
                {
                    "label": record.label,
                    "original_id": record.original_id,
                    "sdk_id": sdk_by_label[record.label],
                    "text_sha256": (
                        record.raw_text_sha256 if self.chunk_mode == "raw" else record.text_sha256
                    ),
                }
                for record in self.original
            ]
            _write_json(
                self.report_dir / "evidence_map.json",
                {"status": "validated", "entries": entries},
            )

    async def _entity_snapshot(self) -> list[dict[str, Any]]:
        rows = await self.rag.query(
            "MATCH (e:__Entity__) "
            "RETURN e.id, labels(e), e.name, e.aliases, e.description ORDER BY e.id"
        )
        return [
            {
                "id": row[0],
                "labels": row[1],
                "name": row[2],
                "aliases": row[3],
                "description": row[4],
            }
            for row in rows
        ]

    def _hard_negative_flags(self, after: list[dict[str, Any]]) -> list[dict[str, Any]]:
        groups = [
            ("search_family", {"Search", "Search Index", "Search Indexer"}),
            ("session_family", {"Session Cache", "Sessions Redis"}),
            ("fraud_family", {"Fraud", "Fraud Scorer"}),
            ("adr_family", {"ADR-001", "ADR-002"}),
            ("incident_family", {"INC-001", "INC-010"}),
        ]
        flags = []
        for entity in after:
            aliases = entity["aliases"] or []
            if isinstance(aliases, str):
                aliases = [aliases]
            surfaces = {entity["name"], *aliases}
            for family, names in groups:
                matched = sorted(names & surfaces)
                if len(matched) >= 2:
                    flags.append(
                        {
                            "family": family,
                            "entity_id": entity["id"],
                            "matched_names": matched,
                            "review_status": "potential_false_merge_unreviewed",
                        }
                    )
        return flags

    def _new_row(self, question, arm: PrimaryArm) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "track": self.track.value,
            "provider": self.config.provider,
            "model": self.config.api_model,
            "arm": arm.value,
            "question_id": question.id,
            "category": question.category,
            "expected_labels": question.expected_chunks,
            "expected_ids": sorted(question.expected_ids),
            "retrieved": [],
            "hit": 0.0,
            "mrr": 0.0,
            "coverage": 0.0,
            "raw_hit": None,
            "raw_mrr": None,
            "raw_coverage": None,
            "abstained": False,
            "latency_ms": {},
            "retrieval_latency_ms": {},
            "query_usage": None,
            "answer": None,
            "answer_status": (
                "legacy_scope_excluded" if question.category == "single_hop" else "pending"
            ),
            "answer_usage": None,
            "citations": [],
            "inline_citations": [],
            "fact_recall": None,
            "fact_accuracy": None,
            "expected_citation_hit": None,
            "citation_review_status": "not_applicable",
            "error": None,
        }

    def evaluate_original(self) -> None:
        for question in self.questions:
            for arm, mode in ORIGINAL_ARMS.items():
                row = self._new_row(question, arm)
                try:
                    response = self.original_retriever.search(
                        SearchRequest(query=question.query, mode=mode)
                    )
                    ids = [passage.chunk.id for passage in response.passages]
                    expected = question.expected_ids
                    row.update(
                        {
                            "retrieved": [
                                {
                                    "rank": rank,
                                    "original_id": passage.chunk.id,
                                    "label": f"{passage.chunk.source_uri}#{passage.chunk.index}",
                                    "score": passage.score,
                                    "score_source": "original_cross_encoder",
                                }
                                for rank, passage in enumerate(response.passages, start=1)
                            ],
                            "hit": hit_at_k(ids, expected),
                            "mrr": reciprocal_rank(ids, expected),
                            "coverage": coverage_at_k(ids, expected),
                            "raw_hit": hit_at_k(ids, expected),
                            "raw_mrr": reciprocal_rank(ids, expected),
                            "raw_coverage": coverage_at_k(ids, expected),
                            "abstained": response.abstained,
                            "latency_ms": response.latency_ms,
                            "retrieval_latency_ms": response.latency_ms,
                        }
                    )
                    if question.category == "multi_hop":
                        before = self.shared_answer_llm.stats.model_dump(mode="json")
                        answer = self.original_retriever.answer(
                            ChatRequest(message=question.query, mode=mode)
                        )
                        after = self.shared_answer_llm.stats.model_dump(mode="json")
                        self._fill_answer(
                            row, question, answer, original_usage_delta(before, after)
                        )
                    elif question.category == "out_of_scope":
                        row["answer_status"] = "gate_only"
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"
                self._append_row(row)

    def _fill_answer(self, row, question, answer, usage) -> None:
        recall, accuracy = answer_fact_metrics(
            answer.answer,
            question.expected_answers,
            answer.abstained,
        )
        row.update(
            {
                "answer": answer.answer,
                "answer_status": "abstained" if answer.abstained else "answered",
                "answer_usage": usage,
                "citations": answer.citations,
                "inline_citations": _inline_citations(answer.answer),
                "fact_recall": recall,
                "fact_accuracy": accuracy,
                "expected_citation_hit": bool(
                    set(question.expected_chunks) & set(answer.citations)
                ),
                "citation_review_status": "pending" if not answer.abstained else "not_applicable",
            }
        )
        row["latency_ms"] = answer.latency_ms
        usage["operations"] = usage["attempts"] = int(not answer.abstained)

    async def _sdk_raw(
        self,
        question,
        arm: PrimaryArm | str,
        *,
        strategy_override: Any = None,
    ) -> dict[str, Any]:
        before = self.sdk_llms[Role.QUERY_KEYWORD].ledger.snapshot()
        started = time.perf_counter()
        strategy = (
            strategy_override
            if strategy_override is not None
            else (self.passage_strategy if arm is PrimaryArm.SDK_PASSAGES else None)
        )
        result = await self.rag.retrieve(question.query, strategy=strategy)
        retrieval_ms = (time.perf_counter() - started) * 1000
        provenance = result.metadata.get("provenance", {})
        chunks = provenance.get("chunks", [])
        records = self.evidence.map_ordered(chunk["id"] for chunk in chunks)
        score_started = time.perf_counter()
        if self.gate_mode == "cross_encoder":
            chunk_scores = provenance.get("chunk_scores")
            if isinstance(chunk_scores, dict) and all(c["id"] in chunk_scores for c in chunks):
                scores = [float(chunk_scores[c["id"]]) for c in chunks]
                score_source = "cross_encoder_boosted"
            else:
                ranked = self.original_retriever._reranker.rerank(
                    question.query,
                    [record.prefixed_text for record in records],
                    len(records),
                )
                by_idx = {idx: float(score) for idx, score in ranked}
                scores = [by_idx.get(idx, 0.0) for idx in range(len(records))]
                score_source = "sdk_cross_encoder"
            raw_top_score = provenance.get("raw_top_score")
            gate_top_score = (
                float(raw_top_score) if raw_top_score is not None else max(scores, default=None)
            )
        else:
            scores = score_evidence(question.query, records, self.sdk_embedder)
            score_source = "application_fastembed_cosine"
            gate_top_score = max(scores) if scores else None
        gate_ms = (time.perf_counter() - score_started) * 1000
        after = self.sdk_llms[Role.QUERY_KEYWORD].ledger.snapshot()
        return {
            "records": records,
            "scores": scores,
            "score_source": score_source,
            "gate_top_score": gate_top_score,
            "chunks": chunks,
            "provenance": provenance,
            "sections": [item.metadata.get("section") for item in result.items],
            "retrieval_ms": retrieval_ms,
            "gate_ms": gate_ms,
            "query_usage": usage_delta(before, after),
        }

    async def calibrate(self, arm: PrimaryArm) -> None:
        if self.gate_mode in {"none", "cross_encoder"}:
            threshold = (
                self.original_settings.abstain_score_threshold
                if self.gate_mode == "cross_encoder"
                else None
            )
            self.gates[arm] = EvidenceGate(
                viable=self.gate_mode == "cross_encoder",
                threshold=threshold,
            )
            artifact = {
                "arm": arm.value,
                "graph_name": self.sdk_graph,
                "gate_mode": self.gate_mode,
                "skipped": True,
                "selection": {
                    "viable": self.gate_mode == "cross_encoder",
                    "threshold": threshold,
                    "answerable_answered": 0,
                    "answerable_total": 0,
                    "out_of_scope_abstained": 0,
                    "out_of_scope_total": 0,
                },
            }
            self.report["calibration"][arm.value] = artifact
            _write_json(self.report_dir / f"calibration-{arm.value}.json", artifact)
            return

        rows = []
        for question in self.calibration:
            raw = await self._sdk_raw(question, arm)
            rows.append(calibration_row(question, raw["records"], raw["scores"]))
        gate, details = gate_from_calibration(rows)
        self.gates[arm] = gate
        artifact = {
            "arm": arm.value,
            "graph_name": self.sdk_graph,
            "calibration_sha256": self.calibration_sha256,
            "scorer": "fastembed_cosine_top1",
            "frozen_before_golden": True,
            **details,
        }
        self.report["calibration"][arm.value] = artifact
        _write_json(self.report_dir / f"calibration-{arm.value}.json", artifact)

    def _gate_decision(self, arm: PrimaryArm, raw: dict[str, Any]) -> GateDecision:
        if self.gate_mode == "none":
            return GateDecision(
                viable=False,
                threshold=None,
                top_score=raw["gate_top_score"],
                abstained=False,
                reason="gate_disabled",
            )
        if self.gate_mode == "cross_encoder":
            threshold = self.original_settings.abstain_score_threshold
            top_score = raw["gate_top_score"]
            abstained = top_score is None or top_score < threshold
            return GateDecision(
                viable=True,
                threshold=threshold,
                top_score=top_score,
                abstained=abstained,
                reason="below_threshold" if abstained else "above_threshold",
            )
        return self.gates[arm].decide(raw["scores"])

    async def evaluate_sdk(self, arm: PrimaryArm) -> None:
        for question in self.questions:
            row = self._new_row(question, arm)
            try:
                raw = await self._sdk_raw(question, arm)
                decision = self._gate_decision(arm, raw)
                records = [] if decision.abstained else raw["records"]
                ids = [record.original_id for record in records]
                raw_ids = [record.original_id for record in raw["records"]]
                expected = question.expected_ids
                graph_paths = []
                if arm is PrimaryArm.SDK_MULTIPATH:
                    graph_paths = [
                        *raw["provenance"].get("facts", []),
                        *raw["provenance"].get("relationships", []),
                    ]
                search = SearchResponse(
                    query=question.query,
                    mode=(
                        RetrievalMode.ONTOLOGY_GRAPH
                        if arm is PrimaryArm.SDK_MULTIPATH
                        else RetrievalMode.HYBRID
                    ),
                    passages=(
                        []
                        if decision.abstained
                        else [
                            ScoredPassage(chunk=record.chunk, score=score)
                            for record, score in zip(
                                raw["records"][:8], raw["scores"][:8], strict=True
                            )
                        ]
                    ),
                    graph_paths=graph_paths,
                    latency_ms={
                        "sdk_retrieve": raw["retrieval_ms"],
                        "gate": raw["gate_ms"],
                        "total": round(raw["retrieval_ms"] + raw["gate_ms"], 2),
                    },
                    abstained=decision.abstained,
                )
                row.update(
                    {
                        "retrieved": [
                            {
                                "rank": rank,
                                "sdk_id": chunk["id"],
                                "original_id": record.original_id,
                                "label": record.label,
                                "score": score,
                                "score_source": raw["score_source"],
                            }
                            for rank, (chunk, record, score) in enumerate(
                                zip(raw["chunks"], raw["records"], raw["scores"], strict=True),
                                start=1,
                            )
                        ],
                        "hit": hit_at_k(ids, expected),
                        "mrr": reciprocal_rank(ids, expected),
                        "coverage": coverage_at_k(ids, expected),
                        "raw_hit": hit_at_k(raw_ids, expected),
                        "raw_mrr": reciprocal_rank(raw_ids, expected),
                        "raw_coverage": coverage_at_k(raw_ids, expected),
                        "abstained": decision.abstained,
                        "latency_ms": search.latency_ms,
                        "retrieval_latency_ms": search.latency_ms,
                        "query_usage": raw["query_usage"],
                        "gate": {
                            "viable": decision.viable,
                            "threshold": decision.threshold,
                            "top_score": decision.top_score,
                            "reason": decision.reason,
                        },
                        "sections": raw["sections"],
                    }
                )
                if question.category == "multi_hop":
                    before = self.shared_answer_llm.stats.model_dump(mode="json")
                    answer = answer_from_search(search, question.query, self.shared_answer_llm)
                    after = self.shared_answer_llm.stats.model_dump(mode="json")
                    self._fill_answer(row, question, answer, original_usage_delta(before, after))
                elif question.category == "out_of_scope":
                    if self.gate_mode == "none":
                        before = self.shared_answer_llm.stats.model_dump(mode="json")
                        answer = answer_from_search(search, question.query, self.shared_answer_llm)
                        after = self.shared_answer_llm.stats.model_dump(mode="json")
                        self._fill_answer(
                            row, question, answer, original_usage_delta(before, after)
                        )
                        row["prompt_only_refusal_candidate"] = refusal_candidate(answer.answer)
                    else:
                        row["answer_status"] = "gate_only"
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
            self._append_row(row)

    async def evaluate_ablations(self) -> None:
        if not self.include_ablations:
            return
        self._eval_original_no_aliases()
        await self._eval_sdk_boosted()
        await self._eval_sdk_native_completion()
        _write_jsonl(self.report_dir / "ablation_questions.jsonl", self.ablation_rows)

    def _eval_original_no_aliases(self) -> None:
        arm_name = "original_graph_no_aliases"
        no_alias_settings = self.settings.model_copy(
            update={
                "llm_model": self.config.api_model,
                "falkordb_graph_name": f"{self.original_graph}_no_aliases",
                "qdrant_collection": f"{self.original_collection}_no_aliases",
            }
        )
        llm = self._original_llm(Role.EXTRACTION)
        answer_llm = self._original_llm(Role.SHARED_ANSWER)
        graph = FalkorGraphStore(no_alias_settings)
        vector = QdrantVectorStore(no_alias_settings)
        pipeline = IngestPipeline(
            no_alias_settings,
            llm=llm,
            graph=graph,
            vector=vector,
            embedder=self.embedder,
            use_curated_aliases=False,
        )
        retriever = Retriever(
            no_alias_settings,
            graph=graph,
            vector=vector,
            embedder=self.embedder,
            reranker=self.original_retriever._reranker,
            llm=answer_llm,
            use_curated_aliases=False,
        )
        ingest_result = pipeline.ingest_path(Path("corpus"))
        rows: list[dict[str, Any]] = []
        for question in self.questions:
            row = {
                "arm": arm_name,
                "question_id": question.id,
                "category": question.category,
                "expected_ids": sorted(question.expected_ids),
                "hit": 0.0,
                "mrr": 0.0,
                "coverage": 0.0,
                "raw_hit": 0.0,
                "raw_mrr": 0.0,
                "raw_coverage": 0.0,
                "abstained": False,
                "fact_accuracy": None,
                "fact_recall": None,
                "error": None,
            }
            try:
                response = retriever.search(
                    SearchRequest(query=question.query, mode=RetrievalMode.ONTOLOGY_GRAPH)
                )
                ids = [p.chunk.id for p in response.passages]
                expected = question.expected_ids
                row.update(
                    {
                        "hit": hit_at_k(ids, expected),
                        "mrr": reciprocal_rank(ids, expected),
                        "coverage": coverage_at_k(ids, expected),
                        "raw_hit": hit_at_k(ids, expected),
                        "raw_mrr": reciprocal_rank(ids, expected),
                        "raw_coverage": coverage_at_k(ids, expected),
                        "abstained": response.abstained,
                    }
                )
                if question.category == "multi_hop":
                    ans = retriever.answer(
                        ChatRequest(message=question.query, mode=RetrievalMode.ONTOLOGY_GRAPH)
                    )
                    recall, acc = answer_fact_metrics(
                        ans.answer, question.expected_answers, ans.abstained
                    )
                    row["fact_recall"] = recall
                    row["fact_accuracy"] = acc
                    row["answer"] = ans.answer
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
            self.ablation_rows.append(row)
        self.report["ablations"][arm_name] = {
            "ingestion": ingest_result.model_dump(mode="json"),
            "summary": _summarize_ablation_rows(rows),
        }

    async def _eval_sdk_boosted(self) -> None:
        arm_name = "sdk_multipath_boosted"
        boosted_strategy = GraphBoostedMultiPathRetrieval(
            graph_store=GraphStore(self.connection),
            vector_store=VectorStore(
                self.connection,
                embedder=self.sdk_embedder,
                embedding_dimension=EMBEDDING_DIMENSION,
            ),
            embedder=self.sdk_embedder,
            llm=self.sdk_llms[Role.QUERY_KEYWORD],
            reranker=self.original_retriever._reranker,
            graph_boost=self.original_settings.graph_boost,
            graph_provenance_boost=self.original_settings.graph_provenance_boost,
            chunk_top_k=20,
            max_entities=30,
            max_relationships=20,
            rel_top_k=15,
            enable_cypher=False,
        )
        rows: list[dict[str, Any]] = []
        for question in self.questions:
            row = {
                "arm": arm_name,
                "question_id": question.id,
                "category": question.category,
                "hit": 0.0,
                "mrr": 0.0,
                "coverage": 0.0,
                "raw_hit": 0.0,
                "raw_mrr": 0.0,
                "raw_coverage": 0.0,
                "abstained": False,
                "fact_accuracy": None,
                "fact_recall": None,
                "error": None,
            }
            try:
                raw = await self._sdk_raw(
                    question,
                    arm_name,
                    strategy_override=boosted_strategy,
                )
                if self.gate_mode == "cross_encoder":
                    threshold = self.original_settings.abstain_score_threshold
                    top_score = raw["gate_top_score"]
                    abstained = top_score is None or top_score < threshold
                elif self.gate_mode == "cosine_calibrated":
                    abstained = self.gates[PrimaryArm.SDK_MULTIPATH].decide(raw["scores"]).abstained
                else:
                    abstained = False
                records = [] if abstained else raw["records"]
                ids = [r.original_id for r in records]
                raw_ids = [r.original_id for r in raw["records"]]
                expected = question.expected_ids
                row.update(
                    {
                        "hit": hit_at_k(ids, expected),
                        "mrr": reciprocal_rank(ids, expected),
                        "coverage": coverage_at_k(ids, expected),
                        "raw_hit": hit_at_k(raw_ids, expected),
                        "raw_mrr": reciprocal_rank(raw_ids, expected),
                        "raw_coverage": coverage_at_k(raw_ids, expected),
                        "abstained": abstained,
                    }
                )
                if question.category in {"multi_hop", "out_of_scope"} and (
                    question.category == "multi_hop" or self.gate_mode == "none"
                ):
                    search = SearchResponse(
                        query=question.query,
                        mode=RetrievalMode.ONTOLOGY_GRAPH,
                        passages=(
                            []
                            if abstained
                            else [
                                ScoredPassage(chunk=r.chunk, score=s)
                                for r, s in zip(raw["records"][:8], raw["scores"][:8], strict=True)
                            ]
                        ),
                        graph_paths=[
                            *raw["provenance"].get("facts", []),
                            *raw["provenance"].get("relationships", []),
                        ],
                        latency_ms={"total": raw["retrieval_ms"]},
                        abstained=abstained,
                    )
                    ans = answer_from_search(search, question.query, self.shared_answer_llm)
                    if question.category == "multi_hop":
                        recall, acc = answer_fact_metrics(
                            ans.answer, question.expected_answers, ans.abstained
                        )
                        row["fact_recall"] = recall
                        row["fact_accuracy"] = acc
                    else:
                        row["prompt_only_refusal_candidate"] = refusal_candidate(ans.answer)
                    row["answer"] = ans.answer
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
            self.ablation_rows.append(row)
        self.report["ablations"][arm_name] = {"summary": _summarize_ablation_rows(rows)}

    async def _eval_sdk_native_completion(self) -> None:
        arm_name = "sdk_native_completion"
        native_llm = self.sdk_llms.get(Role.NATIVE_COMPLETION) or self.sdk_llms[Role.QUERY_KEYWORD]
        prev_llm = self.rag.llm
        self.rag.llm = native_llm
        rows: list[dict[str, Any]] = []
        try:
            for question in self.questions:
                if question.category not in {"multi_hop", "out_of_scope"}:
                    continue
                row = {
                    "arm": arm_name,
                    "question_id": question.id,
                    "category": question.category,
                    "fact_accuracy": None,
                    "fact_recall": None,
                    "prompt_only_refusal_candidate": False,
                    "error": None,
                }
                try:
                    res = await self.rag.completion(
                        question.query,
                        return_context=True,
                        rewrite_question_with_history=False,
                    )
                    row["answer"] = res.answer
                    if question.category == "multi_hop":
                        recall, acc = answer_fact_metrics(
                            res.answer, question.expected_answers, False
                        )
                        row["fact_recall"] = recall
                        row["fact_accuracy"] = acc
                    else:
                        row["prompt_only_refusal_candidate"] = refusal_candidate(res.answer)
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"
                rows.append(row)
                self.ablation_rows.append(row)
        finally:
            self.rag.llm = prev_llm
        self.report["ablations"][arm_name] = {"summary": _summarize_ablation_rows(rows)}

    def _append_row(self, row: dict[str, Any]) -> None:
        self.rows.append(row)
        _write_jsonl(self.report_dir / "questions.jsonl", self.rows)

    def usage_artifacts(self) -> None:
        events = []
        summaries = {}
        for role, llm in self.sdk_llms.items():
            events.extend(event.model_dump(mode="json") for event in llm.ledger.events)
            summaries[role.value] = llm.ledger.snapshot()
        summaries["original_ingestion"] = self.original_llm.stats.model_dump(mode="json")
        summaries["shared_answers"] = self.shared_answer_llm.stats.model_dump(mode="json")
        _write_jsonl(self.report_dir / "usage.jsonl", events)
        self.report["usage_summary"] = summaries

    def finish(self) -> dict[str, Any]:
        self.usage_artifacts()
        original_health = self.report["original_ingestion"]
        sdk_health = self.report["sdk_ingestion"]
        finalize = sdk_health["finalize"] if sdk_health else None
        checks = {
            "original_52_documents": bool(original_health)
            and original_health["result"]["files"] == 52,
            "original_218_chunks": bool(original_health)
            and original_health["result"]["chunks"] == 218,
            "original_extraction_clean": bool(original_health)
            and original_health["result"]["extraction_failures"] == 0,
            "sdk_52_documents": bool(sdk_health)
            and len(sdk_health["results"]) == 52
            and not sdk_health["errors"],
            "sdk_218_chunks": bool(sdk_health)
            and sum(result["chunks_indexed"] for result in sdk_health["results"]) == 218,
            "sdk_extraction_clean": bool(sdk_health)
            and all(
                not result["metadata"].get("extraction", {}).get("failed_chunks")
                and not result["metadata"].get("extraction", {}).get("relation_failed_chunks")
                and not result["metadata"].get("incomplete_writes")
                for result in sdk_health["results"]
            ),
            "sdk_finalize_clean": bool(finalize)
            and finalize["dedup_pending"] == 0
            and not finalize["dedup_unresolved"]
            and not finalize["description_summary_failures"]
            and not finalize["judge_stats"].get("llm_failed", 0),
            "indexes_ready": bool(finalize)
            and len(finalize["indexes"]) == 6
            and all(finalize["indexes"].values()),
            "evidence_mapping": self.evidence is not None and len(self.evidence.by_sdk_id) == 218,
            "hard_negatives_separate": self.report.get("merge_audit") is not None
            and not self.report["merge_audit"]["hard_negative_flags"],
            "all_retrieval_rows": len(self.rows) == 208
            and all(not row["error"] for row in self.rows),
            "original_answer_scope": sum(
                row["answer_status"] in {"answered", "abstained"}
                for row in self.rows
                if row["arm"] in ORIGINAL_ARMS
            )
            == 50,
            "sdk_answer_scope": sum(
                row["answer_status"] in {"answered", "abstained", "gate_only"}
                for row in self.rows
                if row["arm"] in SDK_ARMS
            )
            == 64,
        }
        self.report["checks"] = checks
        self.report["status"] = "complete" if all(checks.values()) else "incomplete"
        self.report["question_counts"] = {
            "retrieval_rows": len(self.rows),
            "errors": sum(row["error"] is not None for row in self.rows),
            "answered_rows": sum(row["answer_status"] == "answered" for row in self.rows),
            "abstained_answer_rows": sum(row["answer_status"] == "abstained" for row in self.rows),
            "gate_only_rows": sum(row["answer_status"] == "gate_only" for row in self.rows),
            "legacy_scope_excluded": sum(
                row["answer_status"] == "legacy_scope_excluded" for row in self.rows
            ),
        }
        _write_json(self.report_dir / "questions.json", self.rows)
        _write_json(self.report_dir / "report.json", self.report)
        return self.report


def _inline_citations(answer: str) -> list[str]:
    import re

    return re.findall(r"\[([^\[\]]+#\d+)\]", answer)


def _summarize_ablation_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for category in ("single_hop", "multi_hop", "out_of_scope"):
        sub = [r for r in rows if r["category"] == category]
        if not sub:
            continue
        entry: dict[str, Any] = {"count": len(sub)}
        if "hit" in sub[0]:
            entry["hit"] = sum(r["hit"] for r in sub) / len(sub)
            entry["mrr"] = sum(r["mrr"] for r in sub) / len(sub)
            entry["coverage"] = sum(r["coverage"] for r in sub) / len(sub)
            entry["raw_hit"] = sum(r["raw_hit"] for r in sub) / len(sub)
            entry["abstain_rate"] = sum(float(r["abstained"]) for r in sub) / len(sub)
        if category == "multi_hop":
            accs = [r["fact_accuracy"] for r in sub if r.get("fact_accuracy") is not None]
            entry["fact_accuracy"] = sum(accs) / len(accs) if accs else None
            entry["correct_answers"] = sum(a == 1.0 for a in accs)
        if category == "out_of_scope":
            entry["refusal_candidates"] = sum(
                bool(r.get("prompt_only_refusal_candidate")) for r in sub
            )
        out[category] = entry
    return out
