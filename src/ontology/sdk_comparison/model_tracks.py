"""Explicit model tracks and isolated resource naming for SDK experiments."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
from typing import TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING:
    from ontology.config import Settings

QWEN_MODEL = "mlx-community/Qwen3-14B-4bit"
GEMINI_FLASH_MODEL = "gemini-3.6-flash"
GEMINI_FLASH_LITELLM = "gemini/gemini-3.6-flash"
GEMINI_PRO_JUDGE_LITELLM = "gemini/gemini-3.1-pro-preview"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSION = 384


class ModelTrack(StrEnum):
    LOCAL_QWEN = "local_qwen"
    LOCAL_OPENAI = "local_openai"
    API_GEMINI_FLASH = "api_gemini_flash"


class PrimaryArm(StrEnum):
    ORIGINAL_HYBRID = "original_hybrid_fresh"
    ORIGINAL_GRAPH = "original_graph_fresh"
    SDK_MULTIPATH = "sdk_multipath"
    SDK_PASSAGES = "sdk_passages"


class Role(StrEnum):
    EXTRACTION = "extraction"
    QUERY_KEYWORD = "query_keyword"
    DEDUP_JUDGE = "dedup_judge"
    DESCRIPTION_SUMMARY = "description_summary"
    SHARED_ANSWER = "shared_answer"
    NATIVE_COMPLETION = "native_completion"


@dataclass(frozen=True)
class TrackConfig:
    track: ModelTrack
    provider: str
    api_model: str
    sdk_model: str
    max_concurrency: int
    request_timeout_seconds: int
    reasoning_effort: str | None = None


TRACKS = {
    ModelTrack.LOCAL_QWEN: TrackConfig(
        track=ModelTrack.LOCAL_QWEN,
        provider="openai_compatible_local",
        api_model=QWEN_MODEL,
        sdk_model=QWEN_MODEL,
        max_concurrency=1,
        request_timeout_seconds=300,
    ),
    ModelTrack.LOCAL_OPENAI: TrackConfig(
        track=ModelTrack.LOCAL_OPENAI,
        provider="openai_compatible_local",
        api_model=QWEN_MODEL,
        sdk_model=QWEN_MODEL,
        max_concurrency=1,
        request_timeout_seconds=300,
    ),
    ModelTrack.API_GEMINI_FLASH: TrackConfig(
        track=ModelTrack.API_GEMINI_FLASH,
        provider="gemini",
        api_model=GEMINI_FLASH_MODEL,
        sdk_model=GEMINI_FLASH_LITELLM,
        max_concurrency=2,
        request_timeout_seconds=120,
        reasoning_effort="low",
    ),
}

ROLE_OUTPUT_LIMITS = {
    Role.EXTRACTION: 4096,
    Role.QUERY_KEYWORD: 2048,
    Role.DEDUP_JUDGE: 4096,
    Role.DESCRIPTION_SUMMARY: 2048,
    Role.SHARED_ANSWER: 2048,
    Role.NATIVE_COMPLETION: 2048,
}

_RUN_PART = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


def new_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%Sz")
    return f"{stamp}-{uuid4().hex[:8]}"


def get_track(track: ModelTrack | str) -> TrackConfig:
    return TRACKS[ModelTrack(track)]


def resolve_track(
    track: ModelTrack | str,
    settings: "Settings | None" = None,
    *,
    max_concurrency: int | None = None,
) -> TrackConfig:
    resolved_track = ModelTrack(track)
    base = get_track(resolved_track)
    concurrency = (
        max_concurrency
        or (settings.sdk_max_concurrency if settings is not None else None)
        or base.max_concurrency
    )
    if resolved_track is ModelTrack.LOCAL_OPENAI:
        model = settings.llm_model if settings is not None else QWEN_MODEL
        return TrackConfig(
            track=base.track,
            provider=base.provider,
            api_model=model,
            sdk_model=model,
            max_concurrency=concurrency,
            request_timeout_seconds=base.request_timeout_seconds,
            reasoning_effort=base.reasoning_effort,
        )
    if resolved_track is ModelTrack.API_GEMINI_FLASH:
        model = settings.sdk_gemini_model if settings is not None else GEMINI_FLASH_MODEL
        sdk_model = model if model.startswith("gemini/") else f"gemini/{model}"
        api_model = model.removeprefix("gemini/")
        return TrackConfig(
            track=base.track,
            provider=base.provider,
            api_model=api_model,
            sdk_model=sdk_model,
            max_concurrency=concurrency,
            request_timeout_seconds=base.request_timeout_seconds,
            reasoning_effort=base.reasoning_effort,
        )
    return TrackConfig(
        track=base.track,
        provider=base.provider,
        api_model=base.api_model,
        sdk_model=base.sdk_model,
        max_concurrency=concurrency,
        request_timeout_seconds=base.request_timeout_seconds,
        reasoning_effort=base.reasoning_effort,
    )


def validate_run_part(value: str, field: str) -> None:
    if not _RUN_PART.fullmatch(value):
        raise ValueError(f"{field} must contain only lowercase letters, digits, '_' or '-'")


def sdk_graph_name(track: ModelTrack | str, run_id: str, *, purpose: str = "primary") -> str:
    config = get_track(track)
    validate_run_part(run_id, "run_id")
    validate_run_part(purpose, "purpose")
    return f"sdk_{config.track.value}_{purpose}_{run_id}"


def original_graph_name(track: ModelTrack | str, run_id: str) -> str:
    config = get_track(track)
    validate_run_part(run_id, "run_id")
    return f"ontology_original_{config.track.value}_{run_id}"


def original_collection_name(track: ModelTrack | str, run_id: str) -> str:
    config = get_track(track)
    validate_run_part(run_id, "run_id")
    return f"ontology_chunks_{config.track.value}_{run_id}"


def assert_response_model(
    track: ModelTrack | str,
    response_model: str,
    *,
    expected_model: str | None = None,
) -> None:
    config = get_track(track)
    expected = expected_model or config.api_model
    if response_model != expected:
        raise ValueError(
            f"provider fallback detected for {config.track.value}: "
            f"expected {expected!r}, got {response_model!r}"
        )
