"""Model and embedding providers with strict track checks and usage accounting."""

from __future__ import annotations

import time
from contextlib import contextmanager
from contextvars import ContextVar
from ipaddress import ip_address
from typing import Any, Iterator
from urllib.parse import urlparse
from uuid import uuid4

import openai
from graphrag_sdk import Embedder, LiteLLM, LLMInterface
from graphrag_sdk.core.models import ChatMessage, LLMResponse
from pydantic import BaseModel

from ontology.adapters.embeddings import FastEmbedEmbedder
from ontology.adapters.llm import LLMStats, _strip_think_block
from ontology.config import Settings
from ontology.exceptions import ExtractionError
from ontology.sdk_comparison.model_tracks import (
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL,
    ROLE_OUTPUT_LIMITS,
    ModelTrack,
    Role,
    TrackConfig,
    assert_response_model,
    get_track,
    resolve_track,
)

QWEN_REASONING_OFF = {"chat_template_kwargs": {"enable_thinking": False}}


def validate_local_base_url(base_url: str) -> None:
    host = urlparse(base_url).hostname
    if host in {"localhost", "host.containers.internal", "host.docker.internal"}:
        return
    try:
        address = ip_address(host or "")
    except ValueError as exc:
        raise ValueError(f"Qwen endpoint must be local or private, got {host!r}") from exc
    if not (address.is_loopback or address.is_private or address.is_link_local):
        raise ValueError(f"Qwen endpoint must be local or private, got {host!r}")


def redact_text(text: str, secrets: list[str]) -> str:
    redacted = text
    for secret in secrets:
        if secret:
            redacted = redacted.replace(secret, "[REDACTED]")
    return redacted


def _number(source: Any, *paths: tuple[str, ...]) -> int | None:
    for path in paths:
        value = source
        for part in path:
            if isinstance(value, dict):
                value = value.get(part)
            else:
                value = getattr(value, part, None)
            if value is None:
                break
        if value is not None:
            return int(value)
    return None


class UsageEvent(BaseModel):
    role: Role
    operation_id: str
    attempt: int
    requested_model: str
    response_model: str | None = None
    latency_ms: float
    usage_available: bool = False
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    reasoning_tokens: int | None = None
    cached_tokens: int | None = None
    reasoning_stripped: int = 0
    parameters: dict[str, Any] = {}
    error: str | None = None


class UsageLedger:
    def __init__(
        self,
        track: ModelTrack,
        role: Role,
        secrets: list[str] | None = None,
        *,
        expected_model: str | None = None,
    ) -> None:
        self.track = track
        self.role = role
        self.expected_model = expected_model or get_track(track).api_model
        self.events: list[UsageEvent] = []
        self._attempts: dict[str, int] = {}
        self._operation: ContextVar[str | None] = ContextVar(
            f"sdk_usage_{track}_{role}_{uuid4().hex}", default=None
        )
        self._secrets = secrets or []

    @contextmanager
    def operation(self) -> Iterator[str]:
        existing = self._operation.get()
        if existing is not None:
            yield existing
            return
        operation_id = uuid4().hex
        self._attempts.setdefault(operation_id, 0)
        token = self._operation.set(operation_id)
        try:
            yield operation_id
        finally:
            self._operation.reset(token)

    def _next_attempt(self) -> tuple[str, int]:
        operation_id = self._operation.get()
        if operation_id is None:
            raise RuntimeError("provider usage event is outside an operation")
        self._attempts[operation_id] += 1
        return operation_id, self._attempts[operation_id]

    def success(
        self,
        response: Any,
        *,
        latency_ms: float,
        reasoning_stripped: int = 0,
        parameters: dict[str, Any] | None = None,
    ) -> None:
        response_model = getattr(response, "model", None)
        assert_response_model(self.track, response_model or "", expected_model=self.expected_model)
        operation_id, attempt = self._next_attempt()
        usage = getattr(response, "usage", None)
        self.events.append(
            UsageEvent(
                role=self.role,
                operation_id=operation_id,
                attempt=attempt,
                requested_model=self.expected_model,
                response_model=response_model,
                latency_ms=round(latency_ms, 2),
                usage_available=usage is not None,
                prompt_tokens=_number(usage, ("prompt_tokens",), ("input_tokens",)),
                completion_tokens=_number(usage, ("completion_tokens",), ("output_tokens",)),
                total_tokens=_number(usage, ("total_tokens",)),
                reasoning_tokens=_number(
                    usage,
                    ("reasoning_tokens",),
                    ("thoughts_token_count",),
                    ("completion_tokens_details", "reasoning_tokens"),
                    ("output_tokens_details", "reasoning_tokens"),
                ),
                cached_tokens=_number(
                    usage,
                    ("cached_tokens",),
                    ("prompt_tokens_details", "cached_tokens"),
                ),
                reasoning_stripped=reasoning_stripped,
                parameters=parameters or {},
            )
        )

    def failure(self, exc: Exception, *, latency_ms: float, parameters: dict[str, Any]) -> None:
        operation_id, attempt = self._next_attempt()
        self.events.append(
            UsageEvent(
                role=self.role,
                operation_id=operation_id,
                attempt=attempt,
                requested_model=self.expected_model,
                latency_ms=round(latency_ms, 2),
                parameters=parameters,
                error=redact_text(f"{type(exc).__name__}: {exc}", self._secrets),
            )
        )

    def snapshot(self) -> dict[str, Any]:
        def total(field: str) -> int | None:
            values = [
                value
                for event in self.events
                if event.error is None and (value := getattr(event, field)) is not None
            ]
            return sum(values) if values else None

        return {
            "track": self.track.value,
            "role": self.role.value,
            "operations": len(self._attempts),
            "attempts": len(self.events),
            "retries": sum(max(0, attempts - 1) for attempts in self._attempts.values()),
            "failures": sum(event.error is not None for event in self.events),
            "usage_missing": sum(not event.usage_available for event in self.events),
            "prompt_tokens": total("prompt_tokens"),
            "completion_tokens": total("completion_tokens"),
            "reasoning_tokens": total("reasoning_tokens"),
            "cached_tokens": total("cached_tokens"),
            "reasoning_stripped": sum(event.reasoning_stripped for event in self.events),
        }


def _parameters(kwargs: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "temperature",
        "max_tokens",
        "max_completion_tokens",
        "reasoning_effort",
        "drop_params",
    }
    return {key: value for key, value in kwargs.items() if key in allowed}


def _clean_content(content: str) -> tuple[str, int]:
    cleaned = _strip_think_block(content)
    stripped = int(cleaned != content)
    if "<think>" in cleaned or "</think>" in cleaned:
        raise ValueError("unterminated reasoning trace in provider response")
    return cleaned, stripped


class QwenSDKLLM(LLMInterface):
    def __init__(
        self,
        settings: Settings,
        *,
        role: Role = Role.EXTRACTION,
        client: openai.OpenAI | None = None,
        track: ModelTrack = ModelTrack.LOCAL_QWEN,
        track_config: TrackConfig | None = None,
    ) -> None:
        config = track_config or resolve_track(track, settings)
        super().__init__(
            model_name=config.sdk_model,
            model_params={"temperature": 0.0},
            max_concurrency=config.max_concurrency,
        )
        self.track = config.track
        self.role = role
        validate_local_base_url(settings.openai_base_url)
        self.ledger = UsageLedger(
            self.track,
            role,
            [settings.openai_api_key],
            expected_model=config.api_model,
        )
        self._extra_body = (
            QWEN_REASONING_OFF
            if settings.sdk_disable_qwen_thinking and "qwen3" in config.sdk_model.lower()
            else None
        )
        self._client = client or openai.OpenAI(
            base_url=settings.openai_base_url,
            api_key=settings.openai_api_key,
            max_retries=0,
            timeout=config.request_timeout_seconds,
        )

    async def ainvoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
        with self.ledger.operation():
            return await super().ainvoke(prompt, **kwargs)

    def invoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
        with self.ledger.operation():
            started = time.perf_counter()
            parameters = _parameters(kwargs)
            try:
                forbidden = {"model", "api_key", "api_base", "base_url", "extra_body"} & set(kwargs)
                if forbidden:
                    raise ValueError(f"provider override is forbidden: {sorted(forbidden)}")
                temperature = kwargs.pop("temperature", 0.0)
                if temperature != 0.0:
                    raise ValueError("local OpenAI controlled track requires temperature=0")
                max_tokens = kwargs.pop("max_tokens", ROLE_OUTPUT_LIMITS[self.role])
                request_kwargs: dict[str, Any] = {
                    "model": self.model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    **kwargs,
                }
                if self._extra_body is not None:
                    request_kwargs["extra_body"] = self._extra_body
                response = self._client.chat.completions.create(**request_kwargs)
                content, stripped = _clean_content(response.choices[0].message.content or "")
                self.ledger.success(
                    response,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    reasoning_stripped=stripped,
                    parameters=parameters,
                )
                return LLMResponse(content=content)
            except Exception as exc:
                self.ledger.failure(
                    exc,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    parameters=parameters,
                )
                raise


OpenAICompatibleSDKLLM = QwenSDKLLM


class TrackedLiteLLM(LiteLLM):
    def __init__(
        self,
        settings: Settings,
        *,
        role: Role = Role.EXTRACTION,
        track_config: TrackConfig | None = None,
    ) -> None:
        config = track_config or resolve_track(ModelTrack.API_GEMINI_FLASH, settings)
        if settings.gemini_api_key is None:
            raise ValueError("GEMINI_API_KEY is required for api_gemini_flash")
        secret = settings.gemini_api_key.get_secret_value()
        super().__init__(
            model=config.sdk_model,
            api_key=secret,
            temperature=0.0,
            max_tokens=ROLE_OUTPUT_LIMITS[role],
            timeout=config.request_timeout_seconds,
            num_retries=0,
            drop_params=True,
            reasoning_effort=config.reasoning_effort,
        )
        self.max_concurrency = config.max_concurrency
        self.track = config.track
        self.role = role
        self.ledger = UsageLedger(
            self.track,
            role,
            [secret],
            expected_model=config.api_model,
        )

    def invoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
        with self.ledger.operation():
            return super().invoke(prompt, **kwargs)

    async def ainvoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
        with self.ledger.operation():
            return await super().ainvoke(prompt, **kwargs)

    async def ainvoke_messages(self, messages: list[ChatMessage], **kwargs: Any) -> LLMResponse:
        with self.ledger.operation():
            return await super().ainvoke_messages(messages, **kwargs)

    def complete_messages(self, messages: list[ChatMessage], **kwargs: Any) -> Any:
        import litellm

        with self.ledger.operation():
            return self._complete(
                litellm,
                lambda: self._messages_completion_kwargs(messages, **kwargs),
            )

    def _complete(self, litellm: Any, build: Any) -> Any:
        with self.ledger.operation():
            started = time.perf_counter()
            parameters = _parameters(build())
            try:
                response = super()._complete(litellm, build)
                content, stripped = _clean_content(response.choices[0].message.content or "")
                response.choices[0].message.content = content
                self.ledger.success(
                    response,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    reasoning_stripped=stripped,
                    parameters=parameters,
                )
                return response
            except Exception as exc:
                self.ledger.failure(
                    exc,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    parameters=parameters,
                )
                raise

    async def _acomplete(self, litellm: Any, build: Any, **kwargs: Any) -> Any:
        with self.ledger.operation():
            started = time.perf_counter()
            parameters = _parameters(build())
            try:
                response = await super()._acomplete(litellm, build, **kwargs)
                content, stripped = _clean_content(response.choices[0].message.content or "")
                response.choices[0].message.content = content
                self.ledger.success(
                    response,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    reasoning_stripped=stripped,
                    parameters=parameters,
                )
                return response
            except Exception as exc:
                self.ledger.failure(
                    exc,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    parameters=parameters,
                )
                raise


class GeminiOriginalLLM:
    def __init__(
        self,
        settings: Settings,
        *,
        role: Role = Role.EXTRACTION,
        client: TrackedLiteLLM | None = None,
        track_config: TrackConfig | None = None,
    ) -> None:
        self._client = client or TrackedLiteLLM(settings, role=role, track_config=track_config)
        self._role = role
        self.stats = LLMStats()

    @property
    def ledger(self) -> UsageLedger:
        return self._client.ledger

    def _track_usage(self, response: Any) -> None:
        usage = getattr(response, "usage", None)
        if usage is not None:
            self.stats.prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
            self.stats.completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)

    def extract(
        self,
        *,
        system: str,
        prompt: str,
        response_model: type[BaseModel],
        max_retries: int = 2,
    ) -> BaseModel:
        messages = [
            ChatMessage(role="system", content=system),
            ChatMessage(role="user", content=prompt),
        ]
        attempts = 1 + max_retries
        last_error: Exception | None = None
        for attempt_idx in range(attempts):
            self.stats.extraction_attempts += 1
            try:
                response = self._client.complete_messages(
                    messages,
                    response_format=response_model,
                    temperature=0.0,
                    max_tokens=ROLE_OUTPUT_LIMITS[self._role],
                )
            except Exception as exc:
                self.stats.extraction_retries += 1
                last_error = exc
                if attempt_idx < attempts - 1:
                    time.sleep(2**attempt_idx)
                continue
            try:
                self._track_usage(response)
                parsed = getattr(response.choices[0].message, "parsed", None)
                if parsed is None:
                    content = response.choices[0].message.content
                    if not content:
                        self.stats.extraction_failures += 1
                        raise ExtractionError("Gemini returned no structured content")
                    parsed = response_model.model_validate_json(content)
                return parsed
            except ExtractionError:
                raise
            except Exception as exc:
                self.stats.extraction_retries += 1
                last_error = exc
                messages.append(
                    ChatMessage(
                        role="user",
                        content=(
                            f"The previous answer failed validation: "
                            f"{redact_text(str(exc), self._client.ledger._secrets)}. "
                            "Return only JSON that matches the required schema."
                        ),
                    )
                )
        self.stats.extraction_failures += 1
        raise ExtractionError(
            f"structured extraction failed after {attempts} attempts"
        ) from last_error

    def chat(self, *, system: str, message: str) -> str:
        messages = [
            ChatMessage(role="system", content=system),
            ChatMessage(role="user", content=message),
        ]
        response = None
        for attempt_idx in range(3):
            try:
                response = self._client.complete_messages(
                    messages,
                    max_tokens=ROLE_OUTPUT_LIMITS[self._role],
                )
                break
            except Exception:
                if attempt_idx == 2:
                    raise
                time.sleep(2**attempt_idx)
        assert response is not None
        self._track_usage(response)
        content, _ = _clean_content(response.choices[0].message.content or "")
        return content


class FastEmbedSDKAdapter(Embedder):
    def __init__(self, embedder: FastEmbedEmbedder | None = None) -> None:
        self._embedder = embedder or FastEmbedEmbedder()
        self.vector_size = self._embedder.vector_size
        if self.vector_size != EMBEDDING_DIMENSION:
            raise ValueError(f"expected 384-dimensional embeddings, got {self.vector_size}")

    @property
    def model_name(self) -> str:
        return EMBEDDING_MODEL

    def _validate(self, vector: list[float]) -> list[float]:
        if len(vector) != EMBEDDING_DIMENSION:
            raise ValueError(f"expected 384-dimensional embeddings, got {len(vector)}")
        return vector

    def embed_query(self, text: str, **kwargs: Any) -> list[float]:
        return self._validate(self._embedder.embed_query(text).dense)

    def embed_documents(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        return [self._validate(result.dense) for result in self._embedder.embed_documents(texts)]
