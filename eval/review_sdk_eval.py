"""Derive a reviewed report from saved question rows without new provider calls."""

from __future__ import annotations

import argparse
import copy
import json
from datetime import datetime, timezone
from pathlib import Path

from eval.run_eval import coverage_at_k, hit_at_k, reciprocal_rank
from eval.sdk_metrics import (
    paired_analysis,
    render_markdown,
    summarize_answers,
    summarize_retrieval,
)
from ontology.sdk_comparison.spike import _write_json


def enrich_rows(rows: list[dict]) -> list[dict]:
    enriched = copy.deepcopy(rows)
    for row in enriched:
        ids = [item["original_id"] for item in row["retrieved"]]
        expected = set(row["expected_ids"])
        row["raw_hit"] = hit_at_k(ids, expected)
        row["raw_mrr"] = reciprocal_rank(ids, expected)
        row["raw_coverage"] = coverage_at_k(ids, expected)
        latency = row["latency_ms"]
        answer_ms = latency.get("answer", 0.0)
        row["retrieval_latency_ms"] = {"total": round(latency.get("total", 0.0) - answer_ms, 2)}
    return enriched


def review(report_dir: Path) -> dict:
    report = json.loads((report_dir / "report.json").read_text())
    rows = [json.loads(line) for line in (report_dir / "questions.jsonl").read_text().splitlines()]
    enriched = enrich_rows(rows)
    retrieval = summarize_retrieval(enriched)
    gated = {
        key: {field: value for field, value in cell.items() if not field.startswith("raw_")}
        for key, cell in retrieval.items()
    }
    raw = {
        key: {field: cell[field] for field in ("raw_hit", "raw_mrr", "raw_coverage")}
        for key, cell in retrieval.items()
    }
    answers = summarize_answers(enriched)
    analysis = {
        "schema_version": 1,
        "derived_from": str(report_dir / "questions.jsonl"),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "no_new_provider_calls": True,
        "raw_retrieval": raw,
        "gated_retrieval": gated,
        "answers": answers,
        "paired_raw_hit": paired_analysis(enriched, "raw_hit"),
        "paired_gated_hit": paired_analysis(enriched, "hit"),
        "paired_answers": paired_analysis(enriched, "fact_accuracy"),
    }
    sdk_arm_observations = {}
    for category in ("single_hop", "multi_hop", "out_of_scope"):
        multipath = [
            row for row in enriched if row["arm"] == "sdk_multipath" and row["category"] == category
        ]
        passages = [
            row for row in enriched if row["arm"] == "sdk_passages" and row["category"] == category
        ]
        sdk_arm_observations[category] = {
            "same_ordered_sdk_ids": all(
                [item["sdk_id"] for item in left["retrieved"]]
                == [item["sdk_id"] for item in right["retrieved"]]
                for left, right in zip(multipath, passages, strict=True)
            ),
            "same_answers": all(
                left["answer"] == right["answer"]
                for left, right in zip(multipath, passages, strict=True)
            ),
            "multipath_sections": sorted(
                {section for row in multipath for section in row.get("sections", [])}
            ),
            "passage_sections": sorted(
                {section for row in passages for section in row.get("sections", [])}
            ),
        }
    analysis["sdk_arm_observations"] = sdk_arm_observations
    _write_json(report_dir / "review_analysis.json", analysis)
    reviewed_report = copy.deepcopy(report)
    reviewed_report["review"] = {
        "derived_raw_metrics_and_search_latency": True,
        "raw_question_rows_unchanged": True,
        "manual_merge_and_answer_review": "pending",
    }
    markdown = render_markdown(reviewed_report, enriched)
    markdown += (
        "\n## Review derivation\n\n"
        "- Raw metrics and retrieval-only latency were derived from saved question rows; "
        "no model calls were made.\n"
        "- Raw retrieval and gated retrieval are separate outcomes.\n"
        "- Manual merge, changed-answer, and citation reviews remain pending.\n"
    )
    (report_dir / "report-reviewed.md").write_text(markdown)
    return {
        "status": report["status"],
        "review_analysis": str(report_dir / "review_analysis.json"),
        "reviewed_report": str(report_dir / "report-reviewed.md"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(review(args.report_dir), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
