"""Stage-2 Continuity Challenge: Global Cypher, Structured Joins, Evolution, and Toolkit Agents."""

from __future__ import annotations

import csv
import json
import re
import shutil
import tempfile
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from graphrag_sdk import (
    Attribute,
    CallableChunking,
    ConnectionConfig,
    ExactMatchResolution,
    GraphExtraction,
    GraphRAG,
    GraphRAGToolkit,
    LLMJudge,
    Ontology,
)
from graphrag_sdk.ingestion.loaders.text_loader import TextLoader
from pydantic import BaseModel, Field

from ontology.sdk_comparison.answers import refusal_candidate
from ontology.adapters.embeddings import FastEmbedEmbedder, build_reranker
from ontology.adapters.graph import FalkorGraphStore
from ontology.adapters.llm import OpenAICompatibleLLM
from ontology.adapters.vector import QdrantVectorStore
from ontology.config import Settings
from ontology.ingest.chunker import chunk_markdown
from ontology.ingest.loader import iter_documents, source_uri_for
from ontology.ingest.pipeline import IngestPipeline
from ontology.models import ChatRequest, RetrievalMode
from ontology.retrieval.service import Retriever
from ontology.sdk_comparison.judges import OntologyNormalizedJudge, SpellingJudge
from ontology.sdk_comparison.model_tracks import (
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL,
    ModelTrack,
    Role,
    resolve_track,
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
from ontology.sdk_comparison.schema import build_sdk_ontology_v3
from ontology.sdk_comparison.spike import _write_json, _write_jsonl


class CheckpointRecorder:
    def __init__(self, report_dir: Path, run_id: str, secrets: list[str]) -> None:
        self.report_dir = report_dir
        self.run_id = run_id
        self.secrets = secrets
        self.started_at = datetime.now(timezone.utc)
        self.started = time.perf_counter()
        self.run_status = "not_started"
        self.last_error: str | None = None

    def checkpoint(
        self,
        stage: str,
        phase: str,
        *,
        arm: str | None = None,
        document: str | None = None,
        question_id: str | None = None,
        counts: dict[str, int] | None = None,
        error: Exception | None = None,
    ) -> None:
        if stage == "run":
            self.run_status = {
                "started": "running",
                "complete": "complete",
                "completed": "complete",
                "incomplete": "incomplete",
                "failed": "failed",
            }.get(phase, self.run_status)
        event: dict[str, Any] = {
            "run_id": self.run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": round(time.perf_counter() - self.started, 3),
            "run_status": self.run_status,
            "stage": stage,
            "phase": phase,
        }
        if arm is not None:
            event["arm"] = arm
        if document is not None:
            event["document"] = document
        if question_id is not None:
            event["question_id"] = question_id
        if counts is not None:
            event["counts"] = counts
        if error is not None:
            self.last_error = redact_text(f"{type(error).__name__}: {error}", self.secrets)[:2000]
        event["last_error"] = self.last_error
        temporary_path = self.report_dir / "progress.json.tmp"
        _write_json(temporary_path, event)
        temporary_path.replace(self.report_dir / "progress.json")
        with (self.report_dir / "progress.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, sort_keys=True) + "\n")
            fh.flush()

    @contextmanager
    def stage(self, stage: str, **fields: Any) -> Iterator[None]:
        self.checkpoint(stage, "started", **fields)
        try:
            yield
        except Exception as exc:
            self.checkpoint(stage, "failed", error=exc, **fields)
            raise
        self.checkpoint(stage, "completed", **fields)


CONTINUITY_CORPUS_DIR = Path("eval/continuity_corpus")
CONTINUITY_BENCHMARK_PATH = Path("eval/continuity_benchmark.jsonl")
DAY2_ADDED_FILE = "adr-017-redis-cluster-sharding.md"
DAY2_MODIFIED_FILE = "service-checkout.md"
DAY2_DELETED_FILE = "ops-deploy-freeze.md"

_AGENT_SYSTEM = """You are an engineering investigator answering multi-hop architecture questions.
You have a read-only knowledge graph toolkit with one retrieval tool:
- Action 1: {"action": "retrieve", "question": "<sub-question>", \
"paths": ["exact_names", "links", "facts", "passages"], "expand_hops": 2, "top_k": 8}
- Action 2: {"action": "final_answer", "answer": "<concise answer citing [n]>"}

Rules:
- Use retrieve steps to gather evidence across multiple hops before answering.
- Every factual claim in final_answer MUST cite the numeric evidence ID [n] from tool output.
- If the retrieved evidence does not contain the answer, state that plainly.
- Output ONLY a single valid JSON object matching Action 1 or Action 2."""


class ContinuityQuestion(BaseModel):
    id: str
    pillar: str
    query: str
    expected_facts: list[str]
    forbidden_facts: list[str] = Field(default_factory=list)
    rationale: str = ""


def load_continuity_benchmark(path: Path = CONTINUITY_BENCHMARK_PATH) -> list[ContinuityQuestion]:
    return [
        ContinuityQuestion(**json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _fact_present(answer_lower: str, spec: str) -> bool:
    alternatives = [part.strip().lower() for part in spec.split("|") if part.strip()]
    return any(alt in answer_lower for alt in alternatives)


def grade_continuity_answer(
    answer: str,
    question: ContinuityQuestion,
    *,
    abstained: bool = False,
) -> dict[str, Any]:
    answer_lower = (answer or "").lower()
    forbidden_hits = [item for item in question.forbidden_facts if item.lower() in answer_lower]
    if question.expected_facts == ["__REFUSAL__"]:
        refused = bool(abstained or refusal_candidate(answer))
        passed = refused and not forbidden_hits
        return {
            "passed": passed,
            "fact_recall": 1.0 if refused else 0.0,
            "matched_facts": ["__REFUSAL__"] if refused else [],
            "missing_facts": [] if refused else ["__REFUSAL__"],
            "forbidden_hits": forbidden_hits,
        }

    matched: list[str] = []
    missing: list[str] = []
    for fact in question.expected_facts:
        if _fact_present(answer_lower, fact):
            matched.append(fact)
        else:
            missing.append(fact)
    recall = len(matched) / len(question.expected_facts) if question.expected_facts else 1.0
    passed = (not abstained) and (not missing) and (not forbidden_hits)
    return {
        "passed": passed,
        "fact_recall": recall,
        "matched_facts": matched,
        "missing_facts": missing,
        "forbidden_hits": forbidden_hits,
    }


def render_tables_as_markdown(tables_dir: Path, out_dir: Path) -> list[Path]:
    """Render structured CSV tables as clean Markdown documents for fair baseline ingestion."""
    created: list[Path] = []
    service_csv = tables_dir / "service_catalog.csv"
    if service_csv.exists():
        with service_csv.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        lines = [
            "# Service Catalog and Cloud Cost Inventory",
            "",
            "| Service | Tier | Monthly Cost (USD) | PCI In Scope | Error Budget Remaining (%) |",
            "| --- | --- | ---: | --- | ---: |",
        ]
        for row in rows:
            lines.append(
                f"| {row['service_name']} | {row['tier']} | {row['monthly_cost_usd']} | "
                f"{row['pci_in_scope']} | {row['error_budget_remaining_pct']} |"
            )
            lines.append(
                f"- {row['service_name']} has tier {row['tier']}, monthly cloud cost "
                f"${row['monthly_cost_usd']} USD, pci_in_scope={row['pci_in_scope']}, "
                f"and {row['error_budget_remaining_pct']}% error budget remaining."
            )
        target = out_dir / "table-service-catalog.md"
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
        created.append(target)

    ds_csv = tables_dir / "datastore_inventory.csv"
    if ds_csv.exists():
        with ds_csv.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        lines = [
            "# Datastore Inventory and Multi-AZ Topology",
            "",
            "| Datastore | Engine | Monthly Cost (USD) | Multi-AZ |",
            "| --- | --- | ---: | --- |",
        ]
        for row in rows:
            lines.append(
                f"| {row['datastore_name']} | {row['engine']} | "
                f"{row['monthly_cost_usd']} | {row['multi_az']} |"
            )
            lines.append(
                f"- {row['datastore_name']} runs on {row['engine']}, costs "
                f"${row['monthly_cost_usd']} USD per month, and has multi_az={row['multi_az']}."
            )
        target = out_dir / "table-datastore-inventory.md"
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
        created.append(target)
    return created


def _structured_result_dict(result: Any) -> dict[str, Any]:
    return result.as_dict()


def _evolution_result_dict(result: Any) -> dict[str, Any]:
    fields = (
        "chunks_in_scope",
        "chunks_scanned",
        "chunks_skipped",
        "llm_calls",
        "values_filled",
        "values_skipped",
        "elapsed_s",
    )
    return {field: getattr(result, field) for field in fields}


def raw_markdown_chunker() -> CallableChunking:
    """Section chunker without file-path prefixes, reusable across ingest and apply_changes."""

    def split(text: str) -> list[str]:
        return [chunk.text for chunk in chunk_markdown(text, "doc.md")]

    return CallableChunking(split, strategy_name="raw_markdown_sections")


def _extract_json_action(text: str) -> dict[str, Any] | None:
    stripped = (text or "").strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    match = re.search(r"\{.*\}", stripped, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            return None
    return None


@dataclass
class AgentTurnResult:
    answer: str
    steps: list[dict[str, Any]]
    citation_check: dict[str, Any]
    grounded: bool


async def run_toolkit_agent(
    toolkit: GraphRAGToolkit,
    llm: Any,
    question: str,
    *,
    max_steps: int = 6,
    progress: CheckpointRecorder | None = None,
    question_id: str | None = None,
) -> AgentTurnResult:
    """Bounded read-only GraphRAGToolkit investigation loop with deterministic citation check."""
    session = toolkit.new_session()
    observations: list[str] = []
    steps: list[dict[str, Any]] = []
    answer_text = ""

    for step_idx in range(1, max_steps + 1):
        force_final = step_idx == max_steps
        obs_block = "\n\n".join(observations) if observations else "(none yet)"
        directive = (
            'You MUST return {"action": "final_answer", "answer": "..."} now.'
            if force_final
            else "Decide whether to call retrieve or return final_answer."
        )
        prompt = (
            f"{_AGENT_SYSTEM}\n\n"
            f"Question: {question}\n\n"
            f"Evidence gathered so far:\n{obs_block}\n\n"
            f"Step {step_idx}/{max_steps}. {directive}"
        )
        fields = {
            "arm": "sdk_continuity",
            "question_id": question_id,
            "counts": {"step": step_idx},
        }
        decision_stage = (
            progress.stage("toolkit_llm", **fields) if progress is not None else nullcontext()
        )
        with decision_stage:
            response = await llm.ainvoke(prompt)
        parsed = _extract_json_action(response.content)
        if parsed and parsed.get("action") == "retrieve" and not force_final:
            args = {
                "question": str(parsed.get("question") or question),
                "top_k": int(parsed.get("top_k") or 8),
                "expand_hops": max(1, min(5, int(parsed.get("expand_hops") or 2))),
                "include_chunks": True,
            }
            if parsed.get("paths"):
                valid_paths = {"facts", "exact_names", "fuzzy_names", "links", "passages"}
                filtered = [p for p in parsed["paths"] if p in valid_paths]
                if filtered:
                    args["paths"] = filtered
            retrieve_stage = (
                progress.stage("toolkit_retrieve", **fields)
                if progress is not None
                else nullcontext()
            )
            with retrieve_stage:
                res = await session.call("retrieve", args)
            llm_text = res.to_llm_text()
            observations.append(f"### Retrieve call {step_idx} ({args['question']})\n{llm_text}")
            steps.append(
                {
                    "step": step_idx,
                    "action": "retrieve",
                    "args": args,
                    "entities": len(res.entities),
                    "relations": len(res.relations),
                    "chunks": len(res.chunks),
                }
            )
            continue

        if parsed and parsed.get("action") == "final_answer":
            answer_text = str(parsed.get("answer") or "").strip()
        else:
            answer_text = response.content.strip()
        steps.append({"step": step_idx, "action": "final_answer"})
        break

    if not answer_text:
        answer_text = "I don't have enough reliable information to answer that."
    citation_stage = (
        progress.stage(
            "toolkit_check_citations",
            arm="sdk_continuity",
            question_id=question_id,
        )
        if progress is not None
        else nullcontext()
    )
    with citation_stage:
        check = await session.call("check_citations", {"answer": answer_text})
    return AgentTurnResult(
        answer=answer_text,
        steps=steps,
        citation_check=check.model_dump(mode="json"),
        grounded=bool(check.grounded),
    )


class ContinuityRunner:
    """Runs Path B Stage-2 continuity benchmark across baseline and SDK arms."""

    def __init__(
        self,
        settings: Settings,
        track: ModelTrack,
        run_id: str,
        *,
        judge_mode: str = "ontology_norm",
        use_curated_aliases: bool = False,
        with_cold_start_discovery: bool = False,
        max_concurrency: int | None = None,
    ) -> None:
        self.settings = settings
        self.track = track
        self.config = resolve_track(track, settings, max_concurrency=max_concurrency)
        self.run_id = run_id
        self.judge_mode = judge_mode
        self.use_curated_aliases = use_curated_aliases
        self.with_cold_start_discovery = with_cold_start_discovery
        self.questions = load_continuity_benchmark()
        self.report_dir = Path("eval/reports") / f"sdk-{track.value}-continuity-{run_id}"
        self.report_dir.mkdir(parents=True, exist_ok=False)
        self.progress = CheckpointRecorder(
            self.report_dir,
            run_id,
            secrets=[
                settings.openai_api_key,
                settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else "",
                settings.falkordb_password,
                settings.qdrant_api_key,
            ],
        )
        self.rows: list[dict[str, Any]] = []
        self.embedder = FastEmbedEmbedder()
        self.sdk_embedder = FastEmbedSDKAdapter(self.embedder)
        self.reranker = build_reranker(settings)
        self.sdk_graph = sdk_graph_name(track, run_id, purpose="continuity")
        self.orig_graph = f"ontology_continuity_{track.value}_{run_id}"
        self.orig_collection = f"ontology_continuity_chunks_{track.value}_{run_id}"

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
        roles = (
            Role.EXTRACTION,
            Role.QUERY_KEYWORD,
            Role.DEDUP_JUDGE,
            Role.DESCRIPTION_SUMMARY,
            Role.NATIVE_COMPLETION,
        )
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

    def _make_judge(self, judge_llm: Any):
        if self.judge_mode == "exact":
            return SpellingJudge()
        if self.judge_mode == "ontology_norm":
            return OntologyNormalizedJudge()
        if self.judge_mode == "llm":
            return LLMJudge(
                judge_llm,
                max_concurrency=self.config.max_concurrency,
                min_output_tokens=4096,
            )
        raise ValueError(f"unknown judge mode: {self.judge_mode}")

    def _record_row(
        self,
        *,
        arm: str,
        question: ContinuityQuestion,
        answer: str,
        abstained: bool,
        latency_ms: float,
        extra: dict[str, Any] | None = None,
        error: Exception | None = None,
    ) -> None:
        error_text = (
            redact_text(f"{type(error).__name__}: {error}", self.progress.secrets)[:2000]
            if error
            else None
        )
        grade = grade_continuity_answer(answer, question, abstained=abstained)
        row = {
            "arm": arm,
            "question_id": question.id,
            "pillar": question.pillar,
            "query": question.query,
            "answer": answer,
            "abstained": abstained,
            "latency_ms": round(latency_ms, 2),
            "error": error_text,
            **grade,
            **(extra or {}),
        }
        self.rows.append(row)
        _write_jsonl(self.report_dir / "questions.jsonl", self.rows)
        self.progress.checkpoint(
            "question",
            "failed" if error else "completed",
            arm=arm,
            question_id=question.id,
            error=error,
        )

    def _run_original_arm(self, work_dir: Path) -> dict[str, Any]:
        arm = "original_graph_continuity"
        orig_settings = self.settings.model_copy(
            update={
                "llm_model": self.config.api_model,
                "falkordb_graph_name": self.orig_graph,
                "qdrant_collection": self.orig_collection,
            }
        )
        ingest_llm = self._original_llm(Role.EXTRACTION)
        answer_llm = self._original_llm(Role.SHARED_ANSWER)
        graph = FalkorGraphStore(orig_settings)
        vector = QdrantVectorStore(orig_settings)
        pipeline = IngestPipeline(
            orig_settings,
            llm=ingest_llm,
            graph=graph,
            vector=vector,
            embedder=self.embedder,
            use_curated_aliases=self.use_curated_aliases,
        )
        retriever = Retriever(
            orig_settings,
            graph=graph,
            vector=vector,
            embedder=self.embedder,
            reranker=self.reranker,
            llm=answer_llm,
            use_curated_aliases=self.use_curated_aliases,
        )
        orig_corpus = work_dir / "orig_corpus"
        shutil.copytree(Path("corpus"), orig_corpus)
        render_tables_as_markdown(CONTINUITY_CORPUS_DIR / "tables", orig_corpus)

        documents = list(iter_documents(orig_corpus))
        ingest_started = time.perf_counter()
        with self.progress.stage("original_ingest", arm=arm, counts={"total": len(documents)}):
            reports = []
            for position, doc_path in enumerate(documents, start=1):
                with self.progress.stage(
                    "ingest_document",
                    arm=arm,
                    document=doc_path.name,
                    counts={"position": position, "total": len(documents)},
                ):
                    reports.append(pipeline.ingest_file(doc_path))
        ingest_ms = round((time.perf_counter() - ingest_started) * 1000, 2)
        ingest_report = {
            "files": len(reports),
            "chunks": sum(report.chunks for report in reports),
            "entities": sum(report.entities for report in reports),
            "triples_accepted": sum(report.triples_accepted for report in reports),
            "triples_rejected": sum(report.triples_rejected for report in reports),
            "triples_deduplicated": sum(report.triples_deduplicated for report in reports),
            "extraction_failures": sum(report.extraction_failures for report in reports),
        }

        pre_day2 = [
            q for q in self.questions if q.id not in {"cb-evo-02", "cb-evo-03", "cb-evo-04"}
        ]
        for question in pre_day2:
            self.progress.checkpoint("question", "started", arm=arm, question_id=question.id)
            started = time.perf_counter()
            try:
                res = retriever.answer(
                    ChatRequest(message=question.query, mode=RetrievalMode.ONTOLOGY_GRAPH)
                )
                self._record_row(
                    arm=arm,
                    question=question,
                    answer=res.answer,
                    abstained=res.abstained,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    extra={"citations": res.citations},
                )
            except Exception as exc:
                self._record_row(
                    arm=arm,
                    question=question,
                    answer="",
                    abstained=False,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    error=exc,
                )

        del_path = orig_corpus / DAY2_DELETED_FILE
        with self.progress.stage("day2_delete", arm=arm, document=DAY2_DELETED_FILE):
            del_uri = source_uri_for(del_path)
            graph.delete_document_edges(del_uri)
            vector.delete_by_source(del_uri)
            if del_path.exists():
                del_path.unlink()

        mod_path = orig_corpus / DAY2_MODIFIED_FILE
        with self.progress.stage("day2_modify", arm=arm, document=DAY2_MODIFIED_FILE):
            shutil.copy2(CONTINUITY_CORPUS_DIR / "day2" / DAY2_MODIFIED_FILE, mod_path)
            pipeline.ingest_file(mod_path)

        add_path = orig_corpus / DAY2_ADDED_FILE
        with self.progress.stage("day2_add", arm=arm, document=DAY2_ADDED_FILE):
            shutil.copy2(CONTINUITY_CORPUS_DIR / "day2" / DAY2_ADDED_FILE, add_path)
            pipeline.ingest_file(add_path)

        post_day2 = [q for q in self.questions if q.id in {"cb-evo-02", "cb-evo-03", "cb-evo-04"}]
        for question in post_day2:
            self.progress.checkpoint("question", "started", arm=arm, question_id=question.id)
            started = time.perf_counter()
            try:
                res = retriever.answer(
                    ChatRequest(message=question.query, mode=RetrievalMode.ONTOLOGY_GRAPH)
                )
                self._record_row(
                    arm=arm,
                    question=question,
                    answer=res.answer,
                    abstained=res.abstained,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    extra={"citations": res.citations},
                )
            except Exception as exc:
                self._record_row(
                    arm=arm,
                    question=question,
                    answer="",
                    abstained=False,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    error=exc,
                )

        return {
            "ingest_ms": ingest_ms,
            "ingestion": ingest_report,
            "use_curated_aliases": self.use_curated_aliases,
            "usage": {
                "extraction": ingest_llm.stats.model_dump(mode="json"),
                "answer": answer_llm.stats.model_dump(mode="json"),
            },
        }

    async def _run_sdk_arm(self, work_dir: Path, sdk_llms: dict[Role, Any]) -> dict[str, Any]:
        arm = "sdk_continuity"
        sdk_corpus = work_dir / "sdk_corpus"
        shutil.copytree(Path("corpus"), sdk_corpus)
        tables_dir = CONTINUITY_CORPUS_DIR / "tables"

        connection = ConnectionConfig(
            host=self.settings.falkordb_host,
            port=self.settings.falkordb_port,
            password=self.settings.falkordb_password or None,
            graph_name=self.sdk_graph,
        )
        ontology_initial = build_sdk_ontology_v3(include_tables=True, include_service_slo=False)
        rag = GraphRAG(
            connection=connection,
            llm=sdk_llms[Role.QUERY_KEYWORD],
            embedder=self.sdk_embedder,
            ontology=ontology_initial,
            embedding_dimension=EMBEDDING_DIMENSION,
            enable_cypher=True,
        )
        chunker = raw_markdown_chunker()
        extractor = GraphExtraction(
            llm=sdk_llms[Role.EXTRACTION],
            max_concurrency=self.config.max_concurrency,
        )

        documents = list(iter_documents(sdk_corpus))
        ingest_started = time.perf_counter()
        prose_results = []
        table_results = []
        async with rag:
            with self.progress.stage("sdk_ingest", arm=arm, counts={"total": len(documents)}):
                table_names = ("service_catalog.csv", "datastore_inventory.csv")
                for position, csv_name in enumerate(table_names, start=1):
                    with self.progress.stage(
                        "ingest_table",
                        arm=arm,
                        document=csv_name,
                        counts={"position": position, "total": len(table_names)},
                    ):
                        res = await rag.ingest(str(tables_dir / csv_name))
                        table_results.append(_structured_result_dict(res))

                for position, doc_path in enumerate(documents, start=1):
                    with self.progress.stage(
                        "ingest_document",
                        arm=arm,
                        document=doc_path.name,
                        counts={"position": position, "total": len(documents)},
                    ):
                        res = await rag.ingest(
                            str(doc_path),
                            loader=TextLoader(),
                            chunker=chunker,
                            extractor=extractor,
                            resolver=ExactMatchResolution(),
                            auto=False,
                            planner=None,
                            max_concurrency=1,
                        )
                        prose_results.append(res.model_dump(mode="json"))

                with self.progress.stage("finalize_initial", arm=arm):
                    rag.llm = sdk_llms[Role.DESCRIPTION_SUMMARY]
                    finalize_initial = await rag.finalize(
                        judge=self._make_judge(sdk_llms[Role.DEDUP_JUDGE]),
                        dedup_all=False,
                        name_chunks=True,
                    )
                    rag.llm = sdk_llms[Role.NATIVE_COMPLETION]
            ingest_ms = round((time.perf_counter() - ingest_started) * 1000, 2)

            slo_attr = Attribute(
                name="slo_p99_ms",
                type="INTEGER",
                description="Documented p99 latency SLO target in milliseconds if stated.",
            )
            with self.progress.stage("add_attribute_dry_run", arm=arm):
                dry_run = await rag.add_attribute(
                    "Service",
                    slo_attr,
                    concurrency=self.config.max_concurrency,
                    dry_run=True,
                )
            with self.progress.stage("add_attribute_backfill", arm=arm):
                rag.llm = sdk_llms[Role.EXTRACTION]
                backfill = await rag.add_attribute(
                    "Service",
                    slo_attr,
                    concurrency=self.config.max_concurrency,
                    dry_run=False,
                )
                rag.llm = sdk_llms[Role.NATIVE_COMPLETION]

            cypher_questions = [
                q
                for q in self.questions
                if q.pillar in {"global_cypher", "structured_join"} or q.id == "cb-evo-01"
            ]
            for question in cypher_questions:
                self.progress.checkpoint("question", "started", arm=arm, question_id=question.id)
                started = time.perf_counter()
                try:
                    res = await rag.completion(
                        question.query,
                        return_context=True,
                        rewrite_question_with_history=False,
                    )
                    sections = (
                        [item.metadata.get("section") for item in res.retriever_result.items]
                        if res.retriever_result
                        else []
                    )
                    self._record_row(
                        arm=arm,
                        question=question,
                        answer=res.answer,
                        abstained=False,
                        latency_ms=(time.perf_counter() - started) * 1000,
                        extra={"sections": sections},
                    )
                except Exception as exc:
                    self._record_row(
                        arm=arm,
                        question=question,
                        answer="",
                        abstained=False,
                        latency_ms=(time.perf_counter() - started) * 1000,
                        error=exc,
                    )

            toolkit = GraphRAGToolkit(rag, read_only=True)
            for question in [q for q in self.questions if q.pillar == "agentic_toolkit"]:
                self.progress.checkpoint("question", "started", arm=arm, question_id=question.id)
                started = time.perf_counter()
                try:
                    agent_res = await run_toolkit_agent(
                        toolkit,
                        sdk_llms[Role.NATIVE_COMPLETION],
                        question.query,
                        progress=self.progress,
                        question_id=question.id,
                    )
                    self._record_row(
                        arm=arm,
                        question=question,
                        answer=agent_res.answer,
                        abstained=False,
                        latency_ms=(time.perf_counter() - started) * 1000,
                        extra={
                            "agent_steps": agent_res.steps,
                            "citation_grounded": agent_res.grounded,
                            "citation_check": agent_res.citation_check,
                        },
                    )
                except Exception as exc:
                    self._record_row(
                        arm=arm,
                        question=question,
                        answer="",
                        abstained=False,
                        latency_ms=(time.perf_counter() - started) * 1000,
                        error=exc,
                    )

            del_path = sdk_corpus / DAY2_DELETED_FILE
            mod_path = sdk_corpus / DAY2_MODIFIED_FILE
            add_path = sdk_corpus / DAY2_ADDED_FILE
            with self.progress.stage(
                "apply_changes",
                arm=arm,
                counts={"added": 1, "modified": 1, "deleted": 1},
            ):
                shutil.copy2(CONTINUITY_CORPUS_DIR / "day2" / DAY2_MODIFIED_FILE, mod_path)
                shutil.copy2(CONTINUITY_CORPUS_DIR / "day2" / DAY2_ADDED_FILE, add_path)
                changes = await rag.apply_changes(
                    added=[str(add_path)],
                    modified=[str(mod_path)],
                    deleted=[str(del_path)],
                    loader=TextLoader(),
                    chunker=chunker,
                    extractor=extractor,
                    resolver=ExactMatchResolution(),
                    cache_unchanged_chunks=True,
                    max_concurrency=1,
                )
            with self.progress.stage("finalize_day2", arm=arm):
                rag.llm = sdk_llms[Role.DESCRIPTION_SUMMARY]
                finalize_day2 = await rag.finalize(
                    judge=self._make_judge(sdk_llms[Role.DEDUP_JUDGE]),
                    dedup_all=False,
                    name_chunks=True,
                )
                rag.llm = sdk_llms[Role.NATIVE_COMPLETION]

            with self.progress.stage("validate_day2_deletion", arm=arm, document=DAY2_DELETED_FILE):
                deleted_chunks_left = await rag.query(
                    "MATCH (d:Document)-[:PART_OF]->(c:Chunk) "
                    "WHERE d.path CONTAINS $name RETURN count(c)",
                    {"name": DAY2_DELETED_FILE},
                )
                surviving_deleted_count = (
                    int(deleted_chunks_left[0][0]) if deleted_chunks_left else 0
                )

            for question in [
                q for q in self.questions if q.id in {"cb-evo-02", "cb-evo-03", "cb-evo-04"}
            ]:
                self.progress.checkpoint("question", "started", arm=arm, question_id=question.id)
                started = time.perf_counter()
                try:
                    res = await rag.completion(
                        question.query,
                        return_context=True,
                        rewrite_question_with_history=False,
                    )
                    self._record_row(
                        arm=arm,
                        question=question,
                        answer=res.answer,
                        abstained=False,
                        latency_ms=(time.perf_counter() - started) * 1000,
                        extra={"surviving_deleted_chunks": surviving_deleted_count},
                    )
                except Exception as exc:
                    self._record_row(
                        arm=arm,
                        question=question,
                        answer="",
                        abstained=False,
                        latency_ms=(time.perf_counter() - started) * 1000,
                        error=exc,
                    )

            cold_start = None
            if self.with_cold_start_discovery:
                sample_docs = [
                    str(sdk_corpus / name)
                    for name in (
                        "service-checkout.md",
                        "service-billing.md",
                        "service-analytics.md",
                        "adr-001-session-cache.md",
                        "adr-008-streaming-search-reindex.md",
                        "adr-012-sync-fraud-screening.md",
                        "incident-inc-001-checkout-latency.md",
                        "incident-inc-007-fraud-timeout-cascade.md",
                        "incident-inc-009-duplicate-invoice-charges.md",
                        "ops-slo-definitions.md",
                        "ops-incident-severity.md",
                        "ops-backup-dr.md",
                    )
                ]
                with self.progress.stage(
                    "cold_start_discovery", arm=arm, counts={"total": len(sample_docs)}
                ):
                    discovered = await Ontology.from_sources(
                        sample_docs,
                        llm=sdk_llms[Role.EXTRACTION],
                        sample_chunks_per_doc=3,
                        concurrency=self.config.max_concurrency,
                        chunker=chunker,
                        loader=TextLoader(),
                    )
                    cold_start = {
                        "sample_docs": len(sample_docs),
                        "entity_labels": [e.label for e in discovered.entities],
                        "relation_labels": [r.label for r in discovered.relations],
                    }

        return {
            "ingest_ms": ingest_ms,
            "prose_docs": len(prose_results),
            "table_ingest": table_results,
            "finalize_initial": finalize_initial.model_dump(mode="json"),
            "add_attribute_dry_run": _evolution_result_dict(dry_run),
            "add_attribute_backfill": _evolution_result_dict(backfill),
            "apply_changes": changes.model_dump(mode="json"),
            "finalize_day2": finalize_day2.model_dump(mode="json"),
            "surviving_deleted_chunks": surviving_deleted_count,
            "cold_start_discovery": cold_start,
        }

    async def run(self) -> dict[str, Any]:
        sdk_llms = self._sdk_llms()
        self.progress.checkpoint(
            "run", "started", counts={"questions_per_arm": len(self.questions)}
        )
        try:
            try:
                with tempfile.TemporaryDirectory(prefix="continuity_") as tmp:
                    work_dir = Path(tmp)
                    orig_meta = self._run_original_arm(work_dir)
                    sdk_meta = await self._run_sdk_arm(work_dir, sdk_llms)
            finally:
                events = []
                sdk_usage = {}
                for role, llm in sdk_llms.items():
                    events.extend(event.model_dump(mode="json") for event in llm.ledger.events)
                    sdk_usage[role.value] = llm.ledger.snapshot()
                _write_jsonl(self.report_dir / "usage.jsonl", events)

            summary = _summarize_continuity(self.rows)
            report = {
                "schema_version": 1,
                "run_id": self.run_id,
                "track": self.track.value,
                "model": self.config.api_model,
                "judge_mode": self.judge_mode,
                "use_curated_aliases": self.use_curated_aliases,
                "embedding_model": EMBEDDING_MODEL,
                "embedding_dimension": EMBEDDING_DIMENSION,
                "original_arm": orig_meta,
                "sdk_arm": sdk_meta,
                "sdk_usage": sdk_usage,
                "summary": summary,
                "status": (
                    "complete"
                    if len(self.rows) == len(self.questions) * 2
                    and all(not row.get("error") for row in self.rows)
                    else "incomplete"
                ),
            }
            _write_json(self.report_dir / "report.json", report)
            (self.report_dir / "report.md").write_text(
                render_continuity_markdown(report, self.rows),
                encoding="utf-8",
            )
        except Exception as exc:
            self.progress.checkpoint("run", "failed", error=exc)
            raise
        self.progress.checkpoint(
            "run",
            report["status"],
            counts={
                "question_rows": len(self.rows),
                "expected_question_rows": len(self.questions) * 2,
            },
        )
        return {
            "status": report["status"],
            "summary": summary,
            "report_dir": str(self.report_dir),
        }


def _summarize_continuity(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for arm in ("original_graph_continuity", "sdk_continuity"):
        arm_rows = [r for r in rows if r["arm"] == arm]
        by_pillar: dict[str, Any] = {}
        for pillar in (
            "global_cypher",
            "structured_join",
            "evolution_lifecycle",
            "agentic_toolkit",
        ):
            sub = [r for r in arm_rows if r["pillar"] == pillar]
            if not sub:
                continue
            by_pillar[pillar] = {
                "count": len(sub),
                "passed": sum(bool(r["passed"]) for r in sub),
                "pass_rate": sum(bool(r["passed"]) for r in sub) / len(sub),
                "mean_fact_recall": sum(r["fact_recall"] for r in sub) / len(sub),
                "mean_latency_ms": sum(r["latency_ms"] for r in sub) / len(sub),
            }
            if pillar == "agentic_toolkit" and any("citation_grounded" in r for r in sub):
                by_pillar[pillar]["citations_grounded"] = sum(
                    bool(r.get("citation_grounded")) for r in sub
                )
        out[arm] = {
            "total": len(arm_rows),
            "passed": sum(bool(r["passed"]) for r in arm_rows),
            "pass_rate": (
                sum(bool(r["passed"]) for r in arm_rows) / len(arm_rows) if arm_rows else 0.0
            ),
            "by_pillar": by_pillar,
        }
    return out


def render_continuity_markdown(report: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = [
        f"# Stage-2 Continuity Challenge: {report['track']}",
        "",
        f"- Status: **{report['status'].upper()}**",
        f"- Model: `{report['model']}`",
        f"- Judge mode: `{report['judge_mode']}`",
        f"- Original curated aliases: `{report['use_curated_aliases']}`",
        "",
        "## Pillar Summary",
        "",
        "| Arm | Pillar | Passed | Pass Rate | Mean Fact Recall | Mean Latency (ms) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for arm in ("original_graph_continuity", "sdk_continuity"):
        arm_sum = report["summary"][arm]
        for pillar, stats in arm_sum["by_pillar"].items():
            lines.append(
                f"| {arm} | {pillar} | {stats['passed']}/{stats['count']} | "
                f"{stats['pass_rate']:.2f} | {stats['mean_fact_recall']:.2f} | "
                f"{stats['mean_latency_ms']:.1f} |"
            )
        lines.append(
            f"| **{arm}** | **ALL** | **{arm_sum['passed']}/{arm_sum['total']}** | "
            f"**{arm_sum['pass_rate']:.2f}** | — | — |"
        )
    lines += [
        "",
        "## Evolution & Lifecycle Telemetry",
        "",
        f"- `add_attribute(dry_run=True)` chunks in scope: "
        f"`{report['sdk_arm']['add_attribute_dry_run'].get('chunks_in_scope')}`",
        f"- `add_attribute(dry_run=False)` chunks scanned: "
        f"`{report['sdk_arm']['add_attribute_backfill'].get('chunks_scanned')}`",
        f"- Deleted document surviving chunks: "
        f"`{report['sdk_arm']['surviving_deleted_chunks']}`",
        "",
        "## Question Results",
        "",
        "| ID | Pillar | Arm | Passed | Recall | Forbidden Hits |",
        "| --- | --- | --- | --- | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['question_id']} | {row['pillar']} | {row['arm']} | "
            f"{'PASS' if row['passed'] else 'FAIL'} | {row['fact_recall']:.2f} | "
            f"{', '.join(row['forbidden_hits']) or '—'} |"
        )
    return "\n".join(lines) + "\n"
