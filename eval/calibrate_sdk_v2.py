"""Calibrate a frozen SDK graph with v2 data, then optionally evaluate its frozen gate."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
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

from eval.run_eval import load_dataset
from eval.run_sdk_diagnostics import answer_row, fill_answer, load_evidence, refusal_candidate
from ontology.config import get_settings
from ontology.models import RetrievalMode, ScoredPassage, SearchResponse
from ontology.retrieval.service import answer_from_search
from ontology.sdk_comparison.answers import (
    calibration_row,
    gate_from_calibration,
    load_calibration,
    score_evidence,
    validate_calibration_questions,
)
from ontology.sdk_comparison.direct import PassageRouter
from ontology.sdk_comparison.model_tracks import ModelTrack, new_run_id
from ontology.sdk_comparison.schema import build_sdk_ontology
from ontology.sdk_comparison.spike import _write_json, _write_jsonl, build_spike_providers

REPO_ROOT = Path(__file__).resolve().parent.parent
GATE_ANSWER = "I don't have enough reliable information to answer that."


async def main_run(report_dir: Path, run_id: str) -> dict:
    primary = json.loads((report_dir / "report.json").read_text())
    if primary["track"] != ModelTrack.LOCAL_QWEN.value:
        raise ValueError("calibration v2 is restricted to the reviewed Qwen graph")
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

    calibration, calibration_sha256 = load_calibration(Path("eval/sdk_calibration_v2.jsonl"))
    validate_calibration_questions(
        calibration,
        expected_answerable=12,
        expected_unanswerable=12,
    )
    evidence = load_evidence(report_dir)
    golden = [
        question
        for question in load_dataset()
        if question.category in {"multi_hop", "out_of_scope"}
    ]
    providers = build_spike_providers(settings, ModelTrack.LOCAL_QWEN)
    connection = FalkorDBConnection(
        ConnectionConfig(
            host=settings.falkordb_host,
            port=settings.falkordb_port,
            password=settings.falkordb_password or None,
            graph_name=primary["sdk_graph"],
        )
    )
    graph_store = GraphStore(connection)
    vector_store = VectorStore(connection, embedder=providers.embedder, embedding_dimension=384)
    multipath = MultiPathRetrieval(
        graph_store=graph_store,
        vector_store=vector_store,
        embedder=providers.embedder,
        llm=providers.query,
        enable_cypher=False,
    )
    passages = MultiPathRetrieval(
        graph_store=graph_store,
        vector_store=vector_store,
        embedder=providers.embedder,
        llm=providers.query,
        enable_cypher=False,
        router=PassageRouter(),
    )
    rag = GraphRAG(
        connection=connection,
        llm=providers.query,
        embedder=providers.embedder,
        ontology=build_sdk_ontology(),
        retrieval_strategy=multipath,
        embedding_dimension=384,
        enable_cypher=False,
    )
    output_dir = Path("eval/reports") / f"sdk-local_qwen-calibration-v2-{run_id}"
    output_dir.mkdir(parents=True, exist_ok=False)
    gates = {}
    calibration_reports = {}
    golden_rows = []
    errors = []

    async def retrieve(question, arm: str) -> dict[str, Any]:
        started = time.perf_counter()
        retrieved = await rag.retrieve(
            question.query,
            strategy=passages if arm == "sdk_passages" else None,
        )
        provenance = retrieved.metadata.get("provenance", {})
        chunks = provenance.get("chunks", [])
        records = evidence.map_ordered(chunk["id"] for chunk in chunks)
        scores = score_evidence(question.query, records, providers.embedder)
        return {
            "records": records,
            "scores": scores,
            "provenance": provenance,
            "latency_ms": (time.perf_counter() - started) * 1000,
        }

    try:
        async with rag:
            for arm in ("sdk_multipath", "sdk_passages"):
                rows = []
                for question in calibration:
                    raw = await retrieve(question, arm)
                    rows.append(calibration_row(question, raw["records"], raw["scores"]))
                gate, details = gate_from_calibration(rows)
                gates[arm] = gate
                calibration_reports[arm] = {
                    "arm": arm,
                    "calibration_sha256": calibration_sha256,
                    "scorer": "fastembed_cosine_top1",
                    "frozen_before_golden": True,
                    **details,
                }
                _write_json(output_dir / f"calibration-{arm}.json", calibration_reports[arm])

            if all(gate.viable for gate in gates.values()):
                for arm in ("sdk_multipath", "sdk_passages"):
                    gate = gates[arm]
                    for question in golden:
                        row = answer_row(question, arm=arm, answerer="calibrated_v2_shared")
                        try:
                            raw = await retrieve(question, arm)
                            decision = gate.decide(raw["scores"])
                            row["gate"] = {
                                "threshold": decision.threshold,
                                "top_score": decision.top_score,
                                "reason": decision.reason,
                            }
                            row["latency_ms"] = {"total": raw["latency_ms"]}
                            if decision.abstained:
                                row["answer"] = GATE_ANSWER
                                row["answer_status"] = "abstained"
                                row["programmatically_abstained"] = True
                            else:
                                provenance = raw["provenance"]
                                search = SearchResponse(
                                    query=question.query,
                                    mode=(
                                        RetrievalMode.ONTOLOGY_GRAPH
                                        if arm == "sdk_multipath"
                                        else RetrievalMode.HYBRID
                                    ),
                                    passages=[
                                        ScoredPassage(chunk=record.chunk, score=score)
                                        for record, score in zip(
                                            raw["records"][:8], raw["scores"][:8], strict=True
                                        )
                                    ],
                                    graph_paths=(
                                        [
                                            *provenance.get("facts", []),
                                            *provenance.get("relationships", []),
                                        ]
                                        if arm == "sdk_multipath"
                                        else []
                                    ),
                                    latency_ms={"total": raw["latency_ms"]},
                                    abstained=False,
                                )
                                answer = answer_from_search(
                                    search, question.query, providers.original
                                )
                                fill_answer(row, question, answer.answer, answer.citations)
                                row["latency_ms"] = answer.latency_ms
                        except Exception as exc:
                            row["error"] = f"{type(exc).__name__}: {exc}"
                            errors.append(
                                {"arm": arm, "question_id": question.id, "error": row["error"]}
                            )
                        golden_rows.append(row)
                        _write_jsonl(output_dir / "golden.jsonl", golden_rows)
    except Exception as exc:
        errors.append({"stage": "calibration", "error": f"{type(exc).__name__}: {exc}"})

    summary = {}
    for arm in ("sdk_multipath", "sdk_passages"):
        selection = calibration_reports.get(arm, {}).get("selection", {})
        cell = [row for row in golden_rows if row["arm"] == arm]
        multi = [row for row in cell if row["category"] == "multi_hop"]
        oos = [row for row in cell if row["category"] == "out_of_scope"]
        correct = sum(row["fact_accuracy"] == 1.0 for row in multi)
        summary[arm] = {
            "calibration_viable": selection.get("viable", False),
            "threshold": selection.get("threshold"),
            "calibration_answerable_answered": selection.get("answerable_answered"),
            "calibration_answerable_total": selection.get("answerable_total"),
            "calibration_oos_abstained": selection.get("out_of_scope_abstained"),
            "calibration_oos_total": selection.get("out_of_scope_total"),
            "multi_hop_correct": correct,
            "multi_hop_count": len(multi),
            "multi_hop_fact_accuracy": correct / len(multi) if multi else None,
            "answered_rate": (
                sum(row["answer_status"] == "answered" for row in multi) / len(multi)
                if multi
                else None
            ),
            "oos_programmatic_abstention_rate": (
                sum(row["programmatically_abstained"] for row in oos) / len(oos) if oos else None
            ),
            "oos_prompt_refusal_candidates_unreviewed": sum(
                refusal_candidate(row["answer"] or "")
                for row in oos
                if not row["programmatically_abstained"]
            ),
            "oos_review_status": "pending",
        }
    all_viable = all(gate.viable for gate in gates.values()) and len(gates) == 2
    complete = all_viable and len(golden_rows) == 64 and not errors
    report = {
        "schema_version": 1,
        "run_id": run_id,
        "track": ModelTrack.LOCAL_QWEN.value,
        "source_report_dir": str(report_dir),
        "source_graph": primary["sdk_graph"],
        "calibration_sha256": calibration_sha256,
        "no_reingestion": True,
        "golden_evaluated_only_after_freeze": True,
        "status": "complete" if complete else "not_viable" if not all_viable else "incomplete",
        "summary": summary,
        "golden_row_count": len(golden_rows),
        "errors": errors,
    }
    report["usage_summary"] = {
        "query_keyword": providers.query.ledger.snapshot(),
        "shared_answers": providers.original.stats.model_dump(mode="json"),
    }
    _write_json(output_dir / "report.json", report)
    events = [event.model_dump(mode="json") for event in providers.query.ledger.events]
    _write_jsonl(output_dir / "usage.jsonl", events)
    lines = [
        "# Frozen-graph calibration v2",
        "",
        "- Thresholds were frozen before golden evaluation; no re-ingestion or Gemini calls.",
        "- Prompt-refusal candidates and any non-abstained OOS answers require manual review.",
        "",
        f"- Status: **{report['status'].upper()}**",
        "",
        "| Arm | Viable | Threshold | Calibration answered | Calibration OOS | "
        "Multi-hop accuracy | OOS gate rate |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, cell in summary.items():
        lines.append(
            f"| {arm} | {cell['calibration_viable']} | {cell['threshold']} | "
            f"{cell['calibration_answerable_answered']}/{cell['calibration_answerable_total']} | "
            f"{cell['calibration_oos_abstained']}/{cell['calibration_oos_total']} | "
            f"{cell['multi_hop_fact_accuracy']} | {cell['oos_programmatic_abstention_rate']} |"
        )
    (output_dir / "report.md").write_text("\n".join(lines))
    return {"status": report["status"], "summary": summary, "report_dir": str(output_dir)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", required=True, type=Path)
    parser.add_argument("--run-id")
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    try:
        result = asyncio.run(main_run(args.report_dir, args.run_id or new_run_id()))
    except Exception as exc:
        print(json.dumps({"status": "failed", "operator_error": f"{type(exc).__name__}: {exc}"}))
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
