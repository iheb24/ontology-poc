"""Run the Qwen-controlled direct matrix; full Gemini remains separately gated."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

from typing import Literal

import openai

from eval.sdk_metrics import render_markdown
from ontology.sdk_comparison.direct import DirectMatrix, SDK_ARMS
from ontology.sdk_comparison.model_tracks import ModelTrack, new_run_id, resolve_track
from ontology.sdk_comparison.spike import _write_json
from ontology.config import get_settings

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_GOLDEN = "4937a79dae44fa77ef768b9cf35b7c685ae9e88edaab0aa350bf20752e9ab8c2"
EXPECTED_MANIFEST = "ddf2591973b0b2bfe6ef322f5e0877eacf1e6ad7b9ce2771313c32351df9122c"


def preflight(settings, track: ModelTrack, *, max_concurrency: int | None = None) -> None:
    config = resolve_track(track, settings, max_concurrency=max_concurrency)
    if track is ModelTrack.API_GEMINI_FLASH:
        if settings.gemini_api_key is None or not settings.gemini_api_key.get_secret_value():
            raise ValueError("GEMINI_API_KEY is required for api_gemini_flash")
        return
    client = openai.OpenAI(
        base_url=settings.openai_base_url,
        api_key=settings.openai_api_key,
        timeout=15,
        max_retries=0,
    )
    models = {model.id for model in client.models.list().data}
    if config.api_model not in models:
        raise ValueError(
            f"required model {config.api_model!r} is not served; found {sorted(models)}"
        )


def changed_answer_cases(rows: list[dict]) -> list[dict]:
    cases = []
    for left, right in (
        ("sdk_multipath", "original_graph_fresh"),
        ("sdk_multipath", "original_hybrid_fresh"),
        ("sdk_multipath", "sdk_passages"),
    ):
        for question_id in sorted({row["question_id"] for row in rows}):
            left_row = next(
                (row for row in rows if row["question_id"] == question_id and row["arm"] == left),
                None,
            )
            right_row = next(
                (row for row in rows if row["question_id"] == question_id and row["arm"] == right),
                None,
            )
            if not left_row or not right_row or left_row["category"] != "multi_hop":
                continue
            if left_row["fact_accuracy"] is None or right_row["fact_accuracy"] is None:
                continue
            if left_row["fact_accuracy"] != right_row["fact_accuracy"]:
                cases.append(
                    {
                        "question_id": question_id,
                        "left_arm": left,
                        "right_arm": right,
                        "left_fact_accuracy": left_row["fact_accuracy"],
                        "right_fact_accuracy": right_row["fact_accuracy"],
                        "review_status": "pending",
                    }
                )
    return cases


async def run(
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
) -> dict:
    settings = get_settings()
    preflight(settings, track, max_concurrency=max_concurrency)
    matrix = DirectMatrix(
        settings,
        track,
        run_id,
        ontology_version=ontology_version,
        judge_mode=judge_mode,
        calibration_version=calibration_version,
        chunk_mode=chunk_mode,
        gate_mode=gate_mode,
        include_ablations=include_ablations,
        max_concurrency=max_concurrency,
    )
    if matrix.report["golden_sha256"] != EXPECTED_GOLDEN:
        raise ValueError("golden dataset hash differs from the article commit")
    if matrix.report["controlled_manifest_sha256"] != EXPECTED_MANIFEST:
        raise ValueError("controlled corpus/chunk manifest differs from the article commit")
    try:
        matrix.ingest_original()
        await matrix.ingest_sdk()
        matrix.evaluate_original()
        for arm in SDK_ARMS:
            await matrix.calibrate(arm)
            await matrix.evaluate_sdk(arm)
        await matrix.evaluate_ablations()
    except Exception as exc:
        matrix.errors.append({"stage": "run", "error": f"{type(exc).__name__}: {exc}"})
    report = matrix.finish()
    if report["status"] == "complete":
        markdown = render_markdown(report, matrix.rows)
    else:
        checks = "\n".join(
            f"| {name} | {'PASS' if passed else 'FAIL'} |"
            for name, passed in report["checks"].items()
        )
        markdown = (
            f"# Controlled GraphRAG SDK comparison: {track.value}\n\n"
            f"- Run status: **INCOMPLETE**\n"
            f"- Errors: {matrix.errors}\n\n"
            "| Check | Result |\n| --- | --- |\n"
            f"{checks}\n"
        )
    (matrix.report_dir / "report.md").write_text(markdown)
    _write_json(
        matrix.report_dir / "answer_review.json",
        {
            "status": "pending",
            "note": "Manual claim and citation review is required before publication.",
            "cases": changed_answer_cases(matrix.rows),
        },
    )
    return {
        "status": report["status"],
        "checks": report["checks"],
        "question_counts": report["question_counts"],
        "report_dir": str(matrix.report_dir),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--track",
        required=True,
        choices=[track.value for track in ModelTrack],
    )
    parser.add_argument("--run-id")
    parser.add_argument("--ontology-version", choices=["v1", "v2"], default="v1")
    parser.add_argument(
        "--judge-mode",
        choices=["llm", "exact", "ontology_norm"],
        default="llm",
    )
    parser.add_argument("--calibration-version", choices=["v1", "v2"], default="v1")
    parser.add_argument("--chunk-mode", choices=["prefixed", "raw"], default="prefixed")
    parser.add_argument(
        "--gate-mode",
        choices=["cosine_calibrated", "cross_encoder", "none"],
        default="cosine_calibrated",
    )
    parser.add_argument("--include-ablations", action="store_true")
    parser.add_argument("--max-concurrency", type=int)
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    run_id = args.run_id or new_run_id()
    try:
        result = asyncio.run(
            run(
                ModelTrack(args.track),
                run_id,
                ontology_version=args.ontology_version,
                judge_mode=args.judge_mode,
                calibration_version=args.calibration_version,
                chunk_mode=args.chunk_mode,
                gate_mode=args.gate_mode,
                include_ablations=args.include_ablations,
                max_concurrency=args.max_concurrency,
            )
        )
    except Exception as exc:
        print(json.dumps({"status": "failed", "operator_error": f"{type(exc).__name__}: {exc}"}))
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
