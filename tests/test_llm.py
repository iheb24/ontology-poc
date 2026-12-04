"""Unit tests for the OpenAI-compatible LLM adapter (mocked client)."""

from unittest.mock import Mock

import openai
import pytest
from pydantic import BaseModel, ValidationError

from ontology.adapters.llm import OpenAICompatibleLLM
from ontology.config import Settings
from ontology.exceptions import ExtractionError


class MiniOut(BaseModel):
    answer: str


def _validation_error() -> ValidationError:
    try:
        MiniOut.model_validate({})
    except ValidationError as exc:
        return exc
    raise AssertionError("unreachable")


def _parsed_response(parsed) -> Mock:
    return Mock(
        choices=[Mock(message=Mock(parsed=parsed))],
        usage=Mock(prompt_tokens=10, completion_tokens=5),
    )


def make_llm(client) -> OpenAICompatibleLLM:
    return OpenAICompatibleLLM(Settings(_env_file=None, llm_model="test-model"), client=client)


class TestExtract:
    def test_returns_parsed_model(self):
        client = Mock()
        client.beta.chat.completions.parse.return_value = _parsed_response(MiniOut(answer="ok"))
        result = make_llm(client).extract(system="s", prompt="p", response_model=MiniOut)
        assert result.answer == "ok"

    def test_retries_after_validation_error_then_succeeds(self):
        client = Mock()
        client.beta.chat.completions.parse.side_effect = [
            _validation_error(),
            _parsed_response(MiniOut(answer="recovered")),
        ]
        result = make_llm(client).extract(system="s", prompt="p", response_model=MiniOut)
        assert result.answer == "recovered"
        assert client.beta.chat.completions.parse.call_count == 2

    def test_retry_budget_is_bounded_then_raises(self):
        client = Mock()
        client.beta.chat.completions.parse.side_effect = [_validation_error()] * 3
        with pytest.raises(ExtractionError, match="3 attempts"):
            make_llm(client).extract(system="s", prompt="p", response_model=MiniOut, max_retries=2)
        assert client.beta.chat.completions.parse.call_count == 3

    def test_refusal_is_not_retried(self):
        client = Mock()
        client.beta.chat.completions.parse.return_value = _parsed_response(None)
        with pytest.raises(ExtractionError, match="no parsed content"):
            make_llm(client).extract(system="s", prompt="p", response_model=MiniOut)
        assert client.beta.chat.completions.parse.call_count == 1


class TestStats:
    def test_retries_and_tokens_are_tracked(self):
        client = Mock()
        client.beta.chat.completions.parse.side_effect = [
            _validation_error(),
            _parsed_response(MiniOut(answer="ok")),
        ]
        llm = make_llm(client)
        llm.extract(system="s", prompt="p", response_model=MiniOut)
        assert llm.stats.extraction_attempts == 2
        assert llm.stats.extraction_retries == 1
        assert llm.stats.extraction_failures == 0
        assert llm.stats.prompt_tokens == 10
        assert llm.stats.completion_tokens == 5

    def test_failures_are_counted_after_budget_is_spent(self):
        client = Mock()
        client.beta.chat.completions.parse.side_effect = [_validation_error()] * 3
        llm = make_llm(client)
        with pytest.raises(ExtractionError):
            llm.extract(system="s", prompt="p", response_model=MiniOut)
        assert llm.stats.extraction_attempts == 3
        assert llm.stats.extraction_retries == 3
        assert llm.stats.extraction_failures == 1

    def test_refusal_counts_as_failure(self):
        client = Mock()
        client.beta.chat.completions.parse.return_value = _parsed_response(None)
        llm = make_llm(client)
        with pytest.raises(ExtractionError):
            llm.extract(system="s", prompt="p", response_model=MiniOut)
        assert llm.stats.extraction_failures == 1

    def test_length_overrun_is_retried_then_wrapped(self):
        # LengthFinishReasonError extends OpenAIError, not APIError — it must
        # still land in the retry net and end as ExtractionError, never escape.
        client = Mock()
        client.beta.chat.completions.parse.side_effect = openai.LengthFinishReasonError(
            completion=Mock()
        )
        llm = make_llm(client)
        with pytest.raises(ExtractionError, match="3 attempts"):
            llm.extract(system="s", prompt="p", response_model=MiniOut)
        assert client.beta.chat.completions.parse.call_count == 3
        assert llm.stats.extraction_failures == 1


class TestChat:
    def test_returns_message_content(self):
        client = Mock()
        client.chat.completions.create.return_value = Mock(
            choices=[Mock(message=Mock(content="hello"))],
            usage=Mock(prompt_tokens=3, completion_tokens=1),
        )
        llm = make_llm(client)
        assert llm.chat(system="s", message="hi") == "hello"
        assert llm.stats.prompt_tokens == 3

    def test_think_blocks_are_stripped(self):
        client = Mock()
        client.chat.completions.create.return_value = Mock(
            choices=[Mock(message=Mock(content="<think>reasoning\ntrace</think>\nThe answer."))],
            usage=None,
        )
        assert make_llm(client).chat(system="s", message="hi") == "The answer."
