"""Evaluation harness — this report *is* the PoC result.

Runs the golden dataset through retrieval in both modes (hybrid and
ontology_graph) and compares hit@5, MRR and evidence coverage, plus
per-stage latency, ingestion extraction failure/retry rate and token usage.

    uv run python eval/run_eval.py              # ingest the corpus, then evaluate
    uv run python eval/run_eval.py --no-ingest  # evaluate against current stores
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Literal

from pydantic import BaseModel

from ontology.adapters.embeddings import build_embedder, build_reranker
from ontology.adapters.graph import FalkorGraphStore
from ontology.adapters.llm import OpenAICompatibleLLM
from ontology.adapters.vector import QdrantVectorStore
from ontology.config import get_settings
from ontology.ingest.pipeline import IngestPipeline
from ontology.models import ChatRequest, RetrievalMode, SearchRequest
from ontology.retrieval.service import Retriever

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parent
DATASET_PATH = EVAL_DIR / "golden_dataset.jsonl"
REPORTS_DIR = EVAL_DIR / "reports"
CORPUS_DIR = REPO_ROOT / "corpus"

K = 5
MODES = (RetrievalMode.HYBRID, RetrievalMode.ONTOLOGY_GRAPH)
OUT_OF_SCOPE_ABSTAIN_TARGET = 0.8


class GoldenQuestion(BaseModel):
    id: str
    query: str
    category: Literal["single_hop", "multi_hop", "out_of_scope"]
    expected_chunks: list[str] = []  # human-readable "source#index" labels
    expected_answers: list[str] = []  # required ground-truth facts for /chat grading

    @property
    def expected_ids(self) -> set[str]:
        """Expected evidence as real chunk IDs (uuid5 of source#index)."""
        return {str(uuid.uuid5(uuid.NAMESPACE_URL, label)) for label in self.expected_chunks}


def load_dataset(path: Path = DATASET_PATH) -> list[GoldenQuestion]:
    with path.open(encoding="utf-8") as handle:
        return [GoldenQuestion(**json.loads(line)) for line in handle if line.strip()]


def hit_at_k(retrieved: list[str], expected: set[str], k: int = K) -> float:
    return float(bool(expected & set(retrieved[:k])))


def reciprocal_rank(retrieved: list[str], expected: set[str]) -> float:
    for rank, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in expected:
            return 1.0 / rank
    return 0.0


def coverage_at_k(retrieved: list[str], expected: set[str], k: int = K) -> float:
    if not expected:
        return 0.0
    return len(expected & set(retrieved[:k])) / len(expected)


def run_evaluation(retriever: Retriever, dataset: list[GoldenQuestion]) -> list[dict]:
    rows = []
    for question in dataset:
        expected = question.expected_ids
        for mode in MODES:
            response = retriever.search(SearchRequest(query=question.query, mode=mode))
            retrieved = [passage.chunk.id for passage in response.passages]
            rows.append(
                {
                    "id": question.id,
                    "query": question.query,
                    "category": question.category,
                    "mode": mode.value,
                    "hit": hit_at_k(retrieved, expected),
                    "mrr": reciprocal_rank(retrieved, expected),
                    "coverage": coverage_at_k(retrieved, expected),
                    "abstained": response.abstained,
                    "latency_ms": response.latency_ms,
                }
            )
    return rows


def answer_fact_metrics(
    answer: str, expected_answers: list[str], abstained: bool
) -> tuple[float, float]:
    """Return (fact_recall, fact_accuracy) for a /chat response."""
    if abstained or not expected_answers:
        return 0.0, 0.0
    matched = sum(
        1
        for term in expected_answers
        if re.search(rf"\b{re.escape(term)}\b", answer, flags=re.IGNORECASE)
    )
    recall = matched / len(expected_answers)
    accuracy = 1.0 if matched == len(expected_answers) else 0.0
    return recall, accuracy


def run_chat_evaluation(retriever: Retriever, dataset: list[GoldenQuestion]) -> list[dict]:
    """Run multi-hop questions through /chat end-to-end in both modes."""
    rows = []
    for question in dataset:
        if question.category != "multi_hop":
            continue
        for mode in MODES:
            response = retriever.answer(ChatRequest(message=question.query, mode=mode))
            fact_recall, fact_accuracy = answer_fact_metrics(
                response.answer, question.expected_answers, response.abstained
            )
            rows.append(
                {
                    "id": question.id,
                    "mode": mode.value,
                    "abstained": response.abstained,
                    "has_inline_citation": "[" in response.answer and "#" in response.answer,
                    "expected_citation_hit": bool(
                        set(question.expected_chunks) & set(response.citations)
                    ),
                    "fact_recall": fact_recall,
                    "fact_accuracy": fact_accuracy,
                    "answer_ms": response.latency_ms.get("answer", 0.0),
                }
            )
    return rows


def aggregate(rows: list[dict]) -> dict[str, dict[str, dict[str, float]]]:
    """Mean metrics per (category, mode), including abstention rate."""
    agg: dict[str, dict[str, dict[str, float]]] = {}
    categories = sorted({row["category"] for row in rows})
    for category in categories:
        for mode in MODES:
            cell = [
                row for row in rows if row["category"] == category and row["mode"] == mode.value
            ]
            if not cell:
                continue
            agg.setdefault(category, {})[mode.value] = {
                "hit": mean(row["hit"] for row in cell),
                "mrr": mean(row["mrr"] for row in cell),
                "coverage": mean(row["coverage"] for row in cell),
                "abstain_rate": mean(float(row["abstained"]) for row in cell),
            }
    return agg


def mean_latency(rows: list[dict]) -> dict[str, dict[str, float]]:
    """Mean per-stage latency per mode."""
    result: dict[str, dict[str, float]] = {}
    for mode in MODES:
        mode_rows = [row for row in rows if row["mode"] == mode.value]
        stages = sorted({stage for row in mode_rows for stage in row["latency_ms"]})
        result[mode.value] = {
            stage: round(
                mean(row["latency_ms"][stage] for row in mode_rows if stage in row["latency_ms"]), 2
            )
            for stage in stages
        }
    return result


def verdict(agg: dict[str, dict[str, dict[str, float]]]) -> tuple[bool, list[str]]:
    """The PoC contract: graph wins on multi-hop, doesn't regress on
    single-hop, and abstains on out-of-scope."""
    hybrid, graph = RetrievalMode.HYBRID.value, RetrievalMode.ONTOLOGY_GRAPH.value
    mh_h, mh_g = agg["multi_hop"][hybrid], agg["multi_hop"][graph]
    sh_h, sh_g = agg["single_hop"][hybrid], agg["single_hop"][graph]
    oos_g = agg["out_of_scope"][graph]

    beats = (mh_g["hit"], mh_g["mrr"], mh_g["coverage"]) > (
        mh_h["hit"],
        mh_h["mrr"],
        mh_h["coverage"],
    )
    no_regress = sh_g["hit"] >= sh_h["hit"] and sh_g["mrr"] >= sh_h["mrr"]
    abstains = oos_g["abstain_rate"] >= OUT_OF_SCOPE_ABSTAIN_TARGET
    lines = [
        f"- ontology_graph beats hybrid on multi-hop (hit@{K} {mh_g['hit']:.2f} vs "
        f"{mh_h['hit']:.2f}, MRR {mh_g['mrr']:.2f} vs {mh_h['mrr']:.2f}, coverage "
        f"{mh_g['coverage']:.2f} vs {mh_h['coverage']:.2f}): {'YES' if beats else 'NO'}",
        f"- no single-hop regression (hit@{K} {sh_g['hit']:.2f} vs {sh_h['hit']:.2f}, "
        f"MRR {sh_g['mrr']:.2f} vs {sh_h['mrr']:.2f}): {'YES' if no_regress else 'NO'}",
        f"- out-of-scope abstention ≥ {OUT_OF_SCOPE_ABSTAIN_TARGET:.0%} "
        f"({oos_g['abstain_rate']:.0%}): {'YES' if abstains else 'NO'}",
    ]
    return beats and no_regress and abstains, lines


def render_report(
    settings,
    dataset: list[GoldenQuestion],
    rows: list[dict],
    agg: dict,
    verdict_lines: list[str],
    passed: bool,
    ingest_report,
    llm_stats,
    chat_rows: list[dict] | None = None,
) -> str:
    counts = {
        category: sum(1 for q in dataset if q.category == category)
        for category in ("single_hop", "multi_hop", "out_of_scope")
    }
    lines = [
        "# Evaluation report — ontology-poc",
        "",
        f"- Date: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"- Model: {settings.llm_model} (via {settings.openai_base_url})",
        f"- Embedder: {settings.embedder_backend} · Reranker: {settings.reranker_backend}",
        f"- Questions: {len(dataset)} ({counts['single_hop']} single-hop, "
        f"{counts['multi_hop']} multi-hop, {counts['out_of_scope']} out-of-scope)",
        "",
        f"## Verdict: {'PASS' if passed else 'FAIL'}",
        "",
        *verdict_lines,
        "",
        "## Retrieval metrics by category",
        "",
        f"| Category | Mode | hit@{K} | MRR | coverage@{K} | abstain rate |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for category in ("single_hop", "multi_hop", "out_of_scope"):
        for mode in MODES:
            cell = agg[category][mode.value]
            lines.append(
                f"| {category} | {mode.value} | {cell['hit']:.2f} | {cell['mrr']:.2f} "
                f"| {cell['coverage']:.2f} | {cell['abstain_rate']:.2f} |"
            )

    latency = mean_latency(rows)
    stages = sorted({stage for mode_latency in latency.values() for stage in mode_latency})
    lines += [
        "",
        "## Per-stage latency (mean ms)",
        "",
        "| Mode | " + " | ".join(stages) + " |",
        "| --- |" + " --- |" * len(stages),
    ]
    for mode in MODES:
        cells = [str(latency[mode.value].get(stage, "—")) for stage in stages]
        lines.append(f"| {mode.value} | " + " | ".join(cells) + " |")

    lines += ["", "## Ingestion", ""]
    if ingest_report is None:
        lines.append("Skipped (--no-ingest).")
    else:
        retry_rate = (
            llm_stats.extraction_retries / llm_stats.extraction_attempts
            if llm_stats.extraction_attempts
            else 0.0
        )
        failure_rate = (
            ingest_report.extraction_failures / ingest_report.chunks
            if ingest_report.chunks
            else 0.0
        )
        lines += [
            f"- {ingest_report.files} files, {ingest_report.chunks} chunks, "
            f"{ingest_report.triples_accepted} triples accepted "
            f"({ingest_report.triples_rejected} rejected, "
            f"{ingest_report.triples_deduplicated} deduplicated)",
            f"- Extraction: {llm_stats.extraction_attempts} attempts, "
            f"{llm_stats.extraction_retries} retries ({retry_rate:.0%}), "
            f"{ingest_report.extraction_failures} failures ({failure_rate:.0%} of chunks)",
            f"- Tokens: {llm_stats.prompt_tokens} prompt, {llm_stats.completion_tokens} completion",
        ]

    lines += [
        "",
        "## Multi-hop detail",
        "",
        f"| Question | hit@{K} hybrid | hit@{K} graph | MRR hybrid | MRR graph "
        "| coverage hybrid | coverage graph |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    multi_hop_rows = [row for row in rows if row["category"] == "multi_hop"]
    for question_id in sorted({row["id"] for row in multi_hop_rows}):
        pair = {row["mode"]: row for row in multi_hop_rows if row["id"] == question_id}
        hybrid_row, graph_row = (
            pair[RetrievalMode.HYBRID.value],
            pair[RetrievalMode.ONTOLOGY_GRAPH.value],
        )
        lines.append(
            f"| {question_id} | {hybrid_row['hit']:.0f} | {graph_row['hit']:.0f} "
            f"| {hybrid_row['mrr']:.2f} | {graph_row['mrr']:.2f} "
            f"| {hybrid_row['coverage']:.2f} | {graph_row['coverage']:.2f} |"
        )

    if chat_rows:
        lines += [
            "",
            "## Multi-hop chat (end-to-end)",
            "",
            "| Mode | answered rate | fact accuracy | fact recall "
            "| inline citation rate | expected citation hit | mean answer ms |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for mode in MODES:
            cell = [row for row in chat_rows if row["mode"] == mode.value]
            if not cell:
                continue
            answered_rate = mean(float(not row["abstained"]) for row in cell)
            fact_accuracy = mean(row.get("fact_accuracy", 0.0) for row in cell)
            fact_recall = mean(row.get("fact_recall", 0.0) for row in cell)
            inline_rate = mean(float(row["has_inline_citation"]) for row in cell)
            citation_hit = mean(float(row["expected_citation_hit"]) for row in cell)
            answer_ms = mean(row["answer_ms"] for row in cell)
            lines.append(
                f"| {mode.value} | {answered_rate:.2f} | {fact_accuracy:.2f} | {fact_recall:.2f} "
                f"| {inline_rate:.2f} | {citation_hit:.2f} | {answer_ms:.2f} |"
            )

        lines += [
            "",
            "## Multi-hop chat detail",
            "",
            "| Question | acc hybrid | acc graph | recall hybrid | recall graph "
            "| cited hybrid | cited graph |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for question_id in sorted({row["id"] for row in chat_rows}):
            pair = {row["mode"]: row for row in chat_rows if row["id"] == question_id}
            hybrid_row = pair.get(RetrievalMode.HYBRID.value)
            graph_row = pair.get(RetrievalMode.ONTOLOGY_GRAPH.value)
            if not hybrid_row or not graph_row:
                continue
            lines.append(
                f"| {question_id} | {hybrid_row.get('fact_accuracy', 0.0):.0f} "
                f"| {graph_row.get('fact_accuracy', 0.0):.0f} "
                f"| {hybrid_row.get('fact_recall', 0.0):.2f} "
                f"| {graph_row.get('fact_recall', 0.0):.2f} "
                f"| {float(hybrid_row['expected_citation_hit']):.0f} "
                f"| {float(graph_row['expected_citation_hit']):.0f} |"
            )

    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-ingest",
        action="store_true",
        help="skip corpus ingestion (evaluate against the current stores)",
    )
    parser.add_argument(
        "--with-chat",
        action="store_true",
        help="also evaluate multi-hop questions end-to-end through /chat",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=CORPUS_DIR,
        help="directory of documents to ingest (default: ./corpus)",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATASET_PATH,
        help="golden dataset JSONL path (default: eval/golden_dataset.jsonl)",
    )
    args = parser.parse_args()

    settings = get_settings()
    llm = OpenAICompatibleLLM(settings)
    embedder = build_embedder(settings)
    reranker = build_reranker(settings)
    graph = FalkorGraphStore(settings)
    vector = QdrantVectorStore(settings)

    ingest_report = None
    if not args.no_ingest:
        pipeline = IngestPipeline(settings, llm=llm, graph=graph, vector=vector, embedder=embedder)
        ingest_report = pipeline.ingest_path(args.corpus)
        print(
            f"ingest: {ingest_report.files} files, {ingest_report.chunks} chunks, "
            f"{ingest_report.triples_accepted} triples, "
            f"{ingest_report.extraction_failures} extraction failures"
        )

    retriever = Retriever(
        settings, graph=graph, vector=vector, embedder=embedder, reranker=reranker, llm=llm
    )
    dataset = load_dataset(args.dataset)
    rows = run_evaluation(retriever, dataset)
    chat_rows = run_chat_evaluation(retriever, dataset) if args.with_chat else None
    agg = aggregate(rows)
    passed, verdict_lines = verdict(agg)
    report = render_report(
        settings,
        dataset,
        rows,
        agg,
        verdict_lines,
        passed,
        ingest_report,
        llm.stats,
        chat_rows=chat_rows,
    )

    REPORTS_DIR.mkdir(exist_ok=True)
    report_path = REPORTS_DIR / f"report-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}.md"
    report_path.write_text(report, encoding="utf-8")

    print(f"\nVerdict: {'PASS' if passed else 'FAIL'}")
    for line in verdict_lines:
        print(line)
    print(f"\nReport written to {report_path}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
