"""Frozen-graph SDK diagnostics: ungated shared answers and native completion."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import openai
from graphrag_sdk import (
    ConnectionConfig,
    FalkorDBConnection,
    GraphRAG,
    GraphStore,
    MultiPathRetrieval,
    VectorStore,
)

from eval.run_eval import answer_fact_metrics, load_dataset
from ontology.config import get_settings
from ontology.models import RetrievalMode, ScoredPassage, SearchResponse
from ontology.retrieval.service import answer_from_search
from ontology.sdk_comparison.answers import refusal_candidate, score_evidence
from ontology.sdk_comparison.chunking import EvidenceMap, build_original_manifest
from ontology.sdk_comparison.direct import PassageRouter
from ontology.sdk_comparison.model_tracks import ModelTrack, Role, new_run_id
from ontology.sdk_comparison.providers import QwenSDKLLM
from ontology.sdk_comparison.schema import sdk_ontology_version
from ontology.sdk_comparison.spike import _write_json, _write_jsonl, build_spike_providers

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_evidence(report_dir: Path) -> EvidenceMap:
    original = build_original_manifest(Path("corpus"))
    by_label = {record.label: record for record in original}
    entries = json.loads((report_dir / "evidence_map.json").read_text())["entries"]
    sdk_by_label = {entry["label"]: entry["sdk_id"] for entry in entries}
    by_sdk = {entry["sdk_id"]: by_label[entry["label"]] for entry in entries}
    return EvidenceMap(
        by_sdk_id=by_sdk,
        by_label=by_label,
        sdk_id_by_label=sdk_by_label,
    )


def answer_row(question, *, arm: str, answerer: str) -> dict[str, Any]:
    return {
        "question_id": question.id,
        "category": question.category,
        "arm": arm,
        "answerer": answerer,
        "answer": None,
        "answer_status": "pending",
        "programmatically_abstained": False,
        "prompt_only_refusal_candidate": False,
        "fact_recall": None,
        "fact_accuracy": None,
        "citations": [],
        "latency_ms": {},
        "error": None,
        "review_status": "pending",
    }


def fill_answer(row: dict[str, Any], question, answer: str, citations: list[str]) -> None:
    row["answer"] = answer
    row["answer_status"] = "answered"
    row["citations"] = citations
    row["prompt_only_refusal_candidate"] = refusal_candidate(answer)
    if question.category == "multi_hop":
        recall, accuracy = answer_fact_metrics(answer, question.expected_answers, False)
        row["fact_recall"] = recall
        row["fact_accuracy"] = accuracy


def paired_gate_comparison(primary_rows: list[dict], diagnostic_rows: list[dict]) -> dict[str, int]:
    result = {
        "recovered_correct_after_ungating": 0,
        "regressed_after_ungating": 0,
        "unchanged_correct": 0,
        "unchanged_incorrect": 0,
    }
    for arm in ("sdk_multipath", "sdk_passages"):
        for question_id in sorted({row["question_id"] for row in primary_rows}):
            before = next(
                (
                    row
                    for row in primary_rows
                    if row["arm"] == arm
                    and row["question_id"] == question_id
                    and row["category"] == "multi_hop"
                ),
                None,
            )
            after = next(
                (
                    row
                    for row in diagnostic_rows
                    if row["arm"] == arm
                    and row["question_id"] == question_id
                    and row["answerer"] == "ungated_shared"
                ),
                None,
            )
            if not before or not after or after["fact_accuracy"] is None:
                continue
            key = (
                "unchanged_correct"
                if before["fact_accuracy"] == 1.0 and after["fact_accuracy"] == 1.0
                else (
                    "recovered_correct_after_ungating"
                    if after["fact_accuracy"] == 1.0
                    else (
                        "regressed_after_ungating"
                        if before["fact_accuracy"] == 1.0
                        else "unchanged_incorrect"
                    )
                )
            )
            result[key] += 1
    return result


async def run(report_dir: Path, run_id: str) -> dict:
    primary = json.loads((report_dir / "report.json").read_text())
    if primary["track"] != ModelTrack.LOCAL_QWEN.value:
        raise ValueError("this diagnostic is currently restricted to the reviewed Qwen graph")
    settings = get_settings()
    required = primary["model"]
    client = openai.OpenAI(
        base_url=settings.openai_base_url,
        api_key=settings.openai_api_key,
        timeout=15,
        max_retries=0,
    )
    models = {model.id for model in client.models.list().data}
    if required not in models:
        raise ValueError(f"required model {required!r} is not served; found {sorted(models)}")

    output_dir = Path("eval/reports") / f"sdk-local_qwen-diagnostics-{run_id}"
    output_dir.mkdir(parents=True, exist_ok=False)
    questions = [
        question
        for question in load_dataset()
        if question.category in {"multi_hop", "out_of_scope"}
    ]
    evidence = load_evidence(report_dir)
    providers = build_spike_providers(settings, ModelTrack.LOCAL_QWEN)
    native_llm = QwenSDKLLM(settings, role=Role.NATIVE_COMPLETION)
    connection = ConnectionConfig(
        host=settings.falkordb_host,
        port=settings.falkordb_port,
        password=settings.falkordb_password or None,
        graph_name=primary["sdk_graph"],
    )
    sdk_connection = FalkorDBConnection(connection)
    graph_store = GraphStore(sdk_connection)
    vector_store = VectorStore(
        sdk_connection,
        embedder=providers.embedder,
        embedding_dimension=384,
    )
    multipath_strategy = MultiPathRetrieval(
        graph_store=graph_store,
        vector_store=vector_store,
        embedder=providers.embedder,
        llm=providers.query,
        enable_cypher=False,
    )
    passage_strategy = MultiPathRetrieval(
        graph_store=graph_store,
        vector_store=vector_store,
        embedder=providers.embedder,
        llm=providers.query,
        enable_cypher=False,
        router=PassageRouter(),
    )
    rag = GraphRAG(
        connection=sdk_connection,
        llm=native_llm,
        embedder=providers.embedder,
        ontology=sdk_ontology_version(primary.get("ontology_version", "v1")),
        retrieval_strategy=multipath_strategy,
        embedding_dimension=384,
        enable_cypher=False,
    )
    rows = []
    async with rag:
        for arm in ("sdk_multipath", "sdk_passages"):
            for question in questions:
                row = answer_row(question, arm=arm, answerer="ungated_shared")
                try:
                    started = time.perf_counter()
                    retrieved = await rag.retrieve(
                        question.query,
                        strategy=passage_strategy if arm == "sdk_passages" else None,
                    )
                    provenance = retrieved.metadata.get("provenance", {})
                    chunks = provenance.get("chunks", [])
                    records = evidence.map_ordered(chunk["id"] for chunk in chunks)
                    scores = score_evidence(question.query, records, providers.embedder)
                    search_ms = (time.perf_counter() - started) * 1000
                    search = SearchResponse(
                        query=question.query,
                        mode=(
                            RetrievalMode.ONTOLOGY_GRAPH
                            if arm == "sdk_multipath"
                            else RetrievalMode.HYBRID
                        ),
                        passages=[
                            ScoredPassage(chunk=record.chunk, score=score)
                            for record, score in zip(records[:8], scores[:8], strict=True)
                        ],
                        graph_paths=(
                            [
                                *provenance.get("facts", []),
                                *provenance.get("relationships", []),
                            ]
                            if arm == "sdk_multipath"
                            else []
                        ),
                        latency_ms={"total": search_ms},
                        abstained=False,
                    )
                    answer = answer_from_search(search, question.query, providers.original)
                    fill_answer(row, question, answer.answer, answer.citations)
                    row["latency_ms"] = answer.latency_ms
                    row["inline_citations"] = re.findall(r"\[([^\[\]]+#\d+)\]", answer.answer)
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"
                rows.append(row)
                _write_jsonl(output_dir / "diagnostics.jsonl", rows)

        for question in questions:
            row = answer_row(question, arm="sdk_multipath", answerer="native_completion")
            try:
                started = time.perf_counter()
                result = await rag.completion(
                    question.query,
                    return_context=True,
                    rewrite_question_with_history=False,
                )
                row["latency_ms"] = {"total": (time.perf_counter() - started) * 1000}
                provenance = (
                    result.retriever_result.metadata.get("provenance", {})
                    if result.retriever_result
                    else {}
                )
                source_paths = [chunk["document_path"] for chunk in provenance.get("chunks", [])]
                fill_answer(row, question, result.answer, source_paths)
                row["native_metadata"] = result.metadata
                row["native_sections"] = (
                    [item.metadata.get("section") for item in result.retriever_result.items]
                    if result.retriever_result
                    else []
                )
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
            _write_jsonl(output_dir / "diagnostics.jsonl", rows)

    summary = {}
    for arm, answerer in (
        ("sdk_multipath", "ungated_shared"),
        ("sdk_passages", "ungated_shared"),
        ("sdk_multipath", "native_completion"),
    ):
        cell = [row for row in rows if row["arm"] == arm and row["answerer"] == answerer]
        multi = [row for row in cell if row["category"] == "multi_hop"]
        oos = [row for row in cell if row["category"] == "out_of_scope"]
        correct = sum(row["fact_accuracy"] == 1.0 for row in multi)
        summary[f"{arm}:{answerer}"] = {
            "multi_hop_count": len(multi),
            "multi_hop_correct": correct,
            "multi_hop_fact_accuracy": correct / len(multi) if multi else None,
            "out_of_scope_count": len(oos),
            "prompt_only_refusal_candidates_unreviewed": sum(
                row["prompt_only_refusal_candidate"] for row in oos
            ),
            "errors": sum(row["error"] is not None for row in cell),
        }
    primary_rows = [
        json.loads(line) for line in (report_dir / "questions.jsonl").read_text().splitlines()
    ]
    report = {
        "schema_version": 1,
        "run_id": run_id,
        "track": ModelTrack.LOCAL_QWEN.value,
        "source_report_dir": str(report_dir),
        "source_graph": primary["sdk_graph"],
        "no_reingestion": True,
        "no_programmatic_gate": True,
        "prompt_refusals_require_review": True,
        "summary": summary,
        "gate_comparison": paired_gate_comparison(primary_rows, rows),
        "row_count": len(rows),
        "errors": sum(row["error"] is not None for row in rows),
        "status": (
            "complete"
            if len(rows) == 96 and all(not row["error"] for row in rows)
            else "incomplete"
        ),
    }
    events = []
    usage = {}
    for role, llm in (
        ("query_keyword", providers.query),
        ("native_completion", native_llm),
    ):
        events.extend(event.model_dump(mode="json") for event in llm.ledger.events)
        usage[role] = llm.ledger.snapshot()
    usage["shared_answers"] = providers.original.stats.model_dump(mode="json")
    report["usage_summary"] = usage
    _write_json(output_dir / "report.json", report)
    _write_jsonl(output_dir / "usage.jsonl", events)
    lines = [
        "# Frozen-graph SDK diagnostics",
        "",
        "- No re-ingestion, programmatic gate, threshold tuning, or Gemini calls.",
        "- Prompt-only refusal candidates require manual review.",
        "",
        "| Arm | Answerer | Multi-hop correct | Multi-hop accuracy | "
        "OOS refusal candidates (unreviewed) | Errors |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for name, cell in summary.items():
        lines.append(
            f"| {name} | {cell['multi_hop_correct']}/{cell['multi_hop_count']} | "
            f"{cell['multi_hop_fact_accuracy']:.2f} | "
            f"{cell['prompt_only_refusal_candidates_unreviewed']}/{cell['out_of_scope_count']} | "
            f"{cell['errors']} |"
        )
    lines += ["", "## Gate comparison", "", json.dumps(report["gate_comparison"], indent=2), ""]
    (output_dir / "report.md").write_text("\n".join(lines))
    return {"status": report["status"], "summary": summary, "report_dir": str(output_dir)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", required=True, type=Path)
    parser.add_argument("--run-id")
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    try:
        result = asyncio.run(run(args.report_dir, args.run_id or new_run_id()))
    except Exception as exc:
        print(json.dumps({"status": "failed", "operator_error": f"{type(exc).__name__}: {exc}"}))
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
