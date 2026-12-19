import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import litellm
import pytest
from pydantic import BaseModel

from ontology.adapters.embeddings import DenseSparse
from ontology.adapters.llm import OpenAICompatibleLLM
from ontology.config import Settings
from ontology.exceptions import ExtractionError
from ontology.sdk_comparison.model_tracks import QWEN_MODEL, ModelTrack
from ontology.sdk_comparison.providers import (
    FastEmbedSDKAdapter,
    GeminiOriginalLLM,
    OpenAICompatibleSDKLLM,
    QwenSDKLLM,
    TrackedLiteLLM,
    validate_local_base_url,
)


class MiniOut(BaseModel):
    answer: str


def response(model, content, *, usage=True, parsed=None):
    return SimpleNamespace(
        model=model,
        choices=[SimpleNamespace(message=SimpleNamespace(content=content, parsed=parsed))],
        usage=(
            SimpleNamespace(
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
                completion_tokens_details=SimpleNamespace(reasoning_tokens=2),
                prompt_tokens_details=SimpleNamespace(cached_tokens=3),
            )
            if usage
            else None
        ),
    )


def qwen_settings(**kwargs):
    return Settings(_env_file=None, **kwargs)


def gemini_settings():
    return Settings(_env_file=None, gemini_api_key="synthetic-gemini-key")


def test_qwen_request_reasoning_cleanup_and_usage():
    client = Mock()
    client.chat.completions.create.return_value = response(
        QWEN_MODEL,
        '<think>private trace</think>{"entities": []}',
    )
    llm = QwenSDKLLM(qwen_settings(), client=client)
    result = llm.invoke("extract")

    assert result.content == '{"entities": []}'
    request = client.chat.completions.create.call_args.kwargs
    assert request["model"] == QWEN_MODEL
    assert request["temperature"] == 0.0
    assert request["max_tokens"] == 4096
    assert request["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    snapshot = llm.ledger.snapshot()
    assert snapshot["operations"] == 1
    assert snapshot["attempts"] == 1
    assert snapshot["prompt_tokens"] == 10
    assert snapshot["completion_tokens"] == 5
    assert snapshot["reasoning_tokens"] == 2
    assert snapshot["cached_tokens"] == 3
    assert snapshot["reasoning_stripped"] == 1


def test_qwen_retries_stay_on_same_model(monkeypatch):
    client = Mock()
    client.chat.completions.create.side_effect = [
        RuntimeError("temporary"),
        response(QWEN_MODEL, "ok"),
    ]
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    llm = QwenSDKLLM(qwen_settings(), client=client)
    result = asyncio.run(llm.ainvoke("hello", max_retries=2))

    assert result.content == "ok"
    assert client.chat.completions.create.call_count == 2
    assert all(
        call.kwargs["model"] == QWEN_MODEL for call in client.chat.completions.create.call_args_list
    )
    snapshot = llm.ledger.snapshot()
    assert snapshot["operations"] == 1
    assert snapshot["attempts"] == 2
    assert snapshot["retries"] == 1
    assert snapshot["failures"] == 1


def test_qwen_rejects_provider_override_and_unterminated_reasoning():
    client = Mock()
    llm = QwenSDKLLM(qwen_settings(), client=client)
    with pytest.raises(ValueError, match="provider override"):
        llm.invoke("hello", model="gemini-3.6-flash")
    client.chat.completions.create.assert_not_called()

    client.chat.completions.create.return_value = response(QWEN_MODEL, "<think>unterminated")
    with pytest.raises(ValueError, match="unterminated reasoning"):
        llm.invoke("hello")


def test_response_model_mismatch_is_a_visible_failure():
    client = Mock()
    client.chat.completions.create.return_value = response("another-model", "ok")
    llm = QwenSDKLLM(qwen_settings(), client=client)
    with pytest.raises(ValueError, match="provider fallback detected"):
        llm.invoke("hello")
    assert llm.ledger.snapshot()["failures"] == 1


def test_qwen_requires_local_or_private_endpoint():
    validate_local_base_url("http://127.0.0.1:8000/v1")
    validate_local_base_url("http://host.containers.internal:8000/v1")
    validate_local_base_url("http://192.168.1.20:8000/v1")
    with pytest.raises(ValueError, match="local or private"):
        QwenSDKLLM(qwen_settings(openai_base_url="https://api.openai.com/v1"), client=Mock())


def test_missing_usage_remains_null():
    client = Mock()
    client.chat.completions.create.return_value = response(QWEN_MODEL, "ok", usage=False)
    llm = QwenSDKLLM(qwen_settings(), client=client)
    llm.invoke("hello")
    snapshot = llm.ledger.snapshot()
    assert snapshot["usage_missing"] == 1
    assert snapshot["prompt_tokens"] is None
    assert snapshot["completion_tokens"] is None


def test_fastembed_adapter_returns_only_validated_dense_vectors():
    embedder = Mock(vector_size=384)
    embedder.embed_query.return_value = DenseSparse(
        dense=[0.1] * 384,
        sparse_indices=[1],
        sparse_values=[0.5],
    )
    embedder.embed_documents.return_value = [
        DenseSparse(dense=[0.2] * 384, sparse_indices=[2], sparse_values=[0.7])
    ]
    adapter = FastEmbedSDKAdapter(embedder)
    assert adapter.model_name == "BAAI/bge-small-en-v1.5"
    assert adapter.embed_query("query") == [0.1] * 384
    assert adapter.embed_documents(["document"]) == [[0.2] * 384]

    embedder.embed_query.return_value.dense = [0.1] * 3
    with pytest.raises(ValueError, match="384-dimensional"):
        adapter.embed_query("bad")


def test_gemini_litellm_request_usage_and_reasoning_cleanup(monkeypatch):
    llm = TrackedLiteLLM(gemini_settings())
    completion = Mock(return_value=response("gemini-3.6-flash", "<think>x</think>ok"))
    monkeypatch.setattr(litellm, "completion", completion)
    result = llm.invoke("hello")

    assert result.content == "ok"
    request = completion.call_args.kwargs
    assert request["model"] == "gemini/gemini-3.6-flash"
    assert request["reasoning_effort"] == "low"
    assert request["drop_params"] is True
    assert request["num_retries"] == 0
    assert request["timeout"] == 120
    assert request["api_key"] == "synthetic-gemini-key"
    assert llm.ledger.snapshot()["reasoning_stripped"] == 1


def test_gemini_async_sdk_path(monkeypatch):
    llm = TrackedLiteLLM(gemini_settings())
    acompletion = AsyncMock(return_value=response("gemini-3.6-flash", "async ok"))
    monkeypatch.setattr(litellm, "acompletion", acompletion)
    result = asyncio.run(llm.ainvoke("hello", max_retries=1))
    assert result.content == "async ok"
    assert acompletion.call_args.kwargs["model"] == "gemini/gemini-3.6-flash"
    assert llm.ledger.snapshot()["operations"] == 1


def test_gemini_error_is_redacted(monkeypatch):
    llm = TrackedLiteLLM(gemini_settings())
    completion = Mock(side_effect=RuntimeError("failed with synthetic-gemini-key"))
    monkeypatch.setattr(litellm, "completion", completion)
    with pytest.raises(RuntimeError):
        llm.invoke("hello")
    event = llm.ledger.events[-1]
    assert "synthetic-gemini-key" not in (event.error or "")
    assert "[REDACTED]" in (event.error or "")


def test_original_gemini_native_structured_extraction(monkeypatch):
    completion = Mock(return_value=response("gemini-3.6-flash", '{"answer":"ok"}'))
    monkeypatch.setattr(litellm, "completion", completion)
    llm = GeminiOriginalLLM(gemini_settings())
    result = llm.extract(system="system", prompt="prompt", response_model=MiniOut)

    assert result == MiniOut(answer="ok")
    request = completion.call_args.kwargs
    assert request["response_format"] is MiniOut
    assert request["messages"][0] == {"role": "system", "content": "system"}
    assert llm.stats.prompt_tokens == 10
    assert llm.stats.completion_tokens == 5


def test_original_gemini_invalid_json_is_bounded(monkeypatch):
    completion = Mock(return_value=response("gemini-3.6-flash", "not-json"))
    monkeypatch.setattr(litellm, "completion", completion)
    llm = GeminiOriginalLLM(gemini_settings())
    with pytest.raises(ExtractionError, match="3 attempts"):
        llm.extract(system="system", prompt="prompt", response_model=MiniOut)
    assert completion.call_count == 3
    assert llm.stats.extraction_retries == 3
    assert llm.stats.extraction_failures == 1


def test_original_openai_defaults_and_opt_in_answer_parameters():
    client = Mock()
    client.chat.completions.create.return_value = response(QWEN_MODEL, "answer")
    llm = OpenAICompatibleLLM(qwen_settings(), client=client)
    assert llm.chat(system="system", message="message") == "answer"
    request = client.chat.completions.create.call_args.kwargs
    assert "temperature" not in request
    assert "max_tokens" not in request
    assert "extra_body" not in request

    controlled = OpenAICompatibleLLM(
        qwen_settings(),
        client=client,
        answer_temperature=0.0,
        answer_max_tokens=2048,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    controlled.chat(system="system", message="message")
    request = client.chat.completions.create.call_args.kwargs
    assert request["temperature"] == 0.0
    assert request["max_tokens"] == 2048
    assert request["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


def test_local_openai_track_omits_qwen_thinking_for_non_qwen_models():
    client = Mock()
    client.chat.completions.create.return_value = response("llama-3.3-70b", "ok")
    settings = qwen_settings(llm_model="llama-3.3-70b")
    llm = OpenAICompatibleSDKLLM(settings, client=client, track=ModelTrack.LOCAL_OPENAI)
    result = llm.invoke("hello")
    assert result.content == "ok"
    request = client.chat.completions.create.call_args.kwargs
    assert request["model"] == "llama-3.3-70b"
    assert "extra_body" not in request


def test_gemini_track_honors_custom_model_setting(monkeypatch):
    settings = Settings(
        _env_file=None,
        gemini_api_key="synthetic-gemini-key",
        sdk_gemini_model="gemini-3.6-flash-custom",
        sdk_max_concurrency=5,
    )
    llm = TrackedLiteLLM(settings)
    assert llm.max_concurrency == 5
    completion = Mock(return_value=response("gemini-3.6-flash-custom", "ok"))
    monkeypatch.setattr(litellm, "completion", completion)
    assert llm.invoke("hello").content == "ok"
    assert completion.call_args.kwargs["model"] == "gemini/gemini-3.6-flash-custom"


def test_original_gemini_chat_retries_transient_error(monkeypatch):
    import time

    completion = Mock(
        side_effect=[
            RuntimeError("503 temporary"),
            response("gemini-3.6-flash", "recovered"),
        ]
    )
    sleep_mock = Mock()
    monkeypatch.setattr(litellm, "completion", completion)
    monkeypatch.setattr(time, "sleep", sleep_mock)
    llm = GeminiOriginalLLM(gemini_settings())
    assert llm.chat(system="system", message="message") == "recovered"
    assert completion.call_count == 2
    sleep_mock.assert_called_once_with(1)
