"""OpenAI-compatible LLM adapter.

Two jobs: structured-output extraction at ingestion time (with a bounded
retry loop — the LLM proposes, Pydantic disposes) and plain chat for the
final answer at query time. Works against any OpenAI-compatible endpoint:
vllm-metal on a Mac, vLLM on CUDA, or an internal gateway.
"""

import re
from typing import TypeVar

import openai
from pydantic import BaseModel, ValidationError

from ontology.config import Settings
from ontology.exceptions import ExtractionError

T = TypeVar("T", bound=BaseModel)

_THINK_BLOCK = re.compile(r"<think>.*?</think>", flags=re.DOTALL)


def _strip_think_block(text: str) -> str:
    """Drop reasoning-model <think> traces from answers (Qwen3 et al.)."""
    return _THINK_BLOCK.sub("", text).strip()


class LLMStats(BaseModel):
    """Cumulative usage counters, read by the eval harness.

    retries counts failed extraction attempts (each triggers a retry);
    failures counts extractions abandoned after the retry budget was spent.
    """

    extraction_attempts: int = 0
    extraction_retries: int = 0
    extraction_failures: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class OpenAICompatibleLLM:
    """Thin wrapper around an OpenAI-compatible chat endpoint."""

    def __init__(
        self,
        settings: Settings,
        client: openai.OpenAI | None = None,
        *,
        answer_temperature: float | None = None,
        answer_max_tokens: int | None = None,
        extra_body: dict | None = None,
    ) -> None:
        self._model = settings.llm_model
        self._answer_temperature = answer_temperature
        self._answer_max_tokens = answer_max_tokens
        self._extra_body = extra_body
        self._client = client or openai.OpenAI(
            base_url=settings.openai_base_url,
            api_key=settings.openai_api_key,
        )
        self.stats = LLMStats()

    def _track_usage(self, response) -> None:
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        self.stats.prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
        self.stats.completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)

    def extract(
        self,
        *,
        system: str,
        prompt: str,
        response_model: type[T],
        max_retries: int = 2,
    ) -> T:
        """Structured output validated against `response_model`.

        Retries at most `max_retries` times on validation/API failure,
        feeding the error back so the model can self-correct. Raises
        ExtractionError once the budget is spent.
        """
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        attempts = 1 + max_retries
        last_error: Exception | None = None
        for _ in range(attempts):
            self.stats.extraction_attempts += 1
            try:
                optional = {"extra_body": self._extra_body} if self._extra_body else {}
                response = self._client.beta.chat.completions.parse(
                    model=self._model,
                    messages=messages,
                    response_format=response_model,
                    temperature=0.0,  # extraction should be deterministic
                    max_tokens=4096,  # runaway generations fail; dense chunks still fit
                    **optional,
                )
                self._track_usage(response)
                parsed = response.choices[0].message.parsed
                if parsed is None:
                    self.stats.extraction_failures += 1
                    raise ExtractionError("LLM returned no parsed content (refusal or truncation)")
                return parsed
            except (ValidationError, openai.OpenAIError) as exc:
                self.stats.extraction_retries += 1
                last_error = exc
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"The previous answer failed validation: {exc}. "
                            "Return only JSON that matches the required schema."
                        ),
                    }
                )
        self.stats.extraction_failures += 1
        raise ExtractionError(
            f"structured extraction failed after {attempts} attempts"
        ) from last_error

    def chat(self, *, system: str, message: str) -> str:
        """Plain free-text completion, used for the final cited answer."""
        optional = {}
        if self._answer_temperature is not None:
            optional["temperature"] = self._answer_temperature
        if self._answer_max_tokens is not None:
            optional["max_tokens"] = self._answer_max_tokens
        if self._extra_body:
            optional["extra_body"] = self._extra_body
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": message},
            ],
            **optional,
        )
        self._track_usage(response)
        content = response.choices[0].message.content or ""
        return _strip_think_block(content)
