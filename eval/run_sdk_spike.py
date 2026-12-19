"""Run one provider's bounded three-document SDK compatibility spike."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

from ontology.config import get_settings
from ontology.sdk_comparison.model_tracks import ModelTrack
from ontology.sdk_comparison.spike import run_spike

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", required=True, choices=[track.value for track in ModelTrack])
    parser.add_argument("--run-id")
    parser.add_argument("--ontology-version", choices=["v1", "v2"], default="v1")
    parser.add_argument("--judge-mode", choices=["llm", "exact"], default="llm")
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    try:
        result = asyncio.run(
            run_spike(
                get_settings(),
                ModelTrack(args.track),
                args.run_id,
                ontology_version=args.ontology_version,
                judge_mode=args.judge_mode,
            )
        )
    except Exception as exc:
        print(json.dumps({"status": "no_go", "operator_error": f"{type(exc).__name__}: {exc}"}))
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "go" else 1


if __name__ == "__main__":
    raise SystemExit(main())
