"""Run the Stage-2 Continuity Challenge (Global Cypher, Structured Joins, Evolution, Toolkit)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

from eval.run_sdk_eval import preflight
from ontology.config import get_settings
from ontology.sdk_comparison.continuity import ContinuityRunner
from ontology.sdk_comparison.model_tracks import ModelTrack, new_run_id
from ontology.sdk_comparison.providers import redact_text

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--track",
        required=True,
        choices=[track.value for track in ModelTrack],
    )
    parser.add_argument("--run-id")
    parser.add_argument(
        "--judge-mode",
        choices=["llm", "exact", "ontology_norm"],
        default="ontology_norm",
    )
    parser.add_argument(
        "--use-curated-aliases",
        action="store_true",
        help="Enable static ALIASES table on the baseline original_graph arm (off by default).",
    )
    parser.add_argument(
        "--with-cold-start-discovery",
        action="store_true",
        help="Also run Ontology.from_sources() on a 12-doc sample.",
    )
    parser.add_argument("--max-concurrency", type=int)
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    run_id = args.run_id or new_run_id()
    settings = get_settings()
    track = ModelTrack(args.track)
    try:
        preflight(settings, track, max_concurrency=args.max_concurrency)
        runner = ContinuityRunner(
            settings,
            track,
            run_id,
            judge_mode=args.judge_mode,
            use_curated_aliases=args.use_curated_aliases,
            with_cold_start_discovery=args.with_cold_start_discovery,
            max_concurrency=args.max_concurrency,
        )
        result = asyncio.run(runner.run())
    except Exception as exc:
        operator_error = redact_text(
            f"{type(exc).__name__}: {exc}",
            [
                settings.openai_api_key,
                settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else "",
                settings.falkordb_password,
                settings.qdrant_api_key,
            ],
        )[:2000]
        print(json.dumps({"status": "failed", "operator_error": operator_error}))
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
