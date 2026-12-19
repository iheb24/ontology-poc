import pytest

from ontology.config import Settings
from ontology.sdk_comparison.model_tracks import (
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL,
    GEMINI_FLASH_LITELLM,
    QWEN_MODEL,
    ModelTrack,
    assert_response_model,
    get_track,
    new_run_id,
    original_collection_name,
    original_graph_name,
    resolve_track,
    sdk_graph_name,
)


def test_track_models_and_embedding_are_explicit():
    qwen = get_track(ModelTrack.LOCAL_QWEN)
    gemini = get_track(ModelTrack.API_GEMINI_FLASH)
    assert qwen.api_model == qwen.sdk_model == QWEN_MODEL
    assert gemini.sdk_model == GEMINI_FLASH_LITELLM
    assert gemini.api_model == "gemini-3.6-flash"
    assert qwen.max_concurrency == 1
    assert gemini.max_concurrency == 2
    assert EMBEDDING_MODEL == "BAAI/bge-small-en-v1.5"
    assert EMBEDDING_DIMENSION == 384


def test_resource_names_are_track_and_run_specific():
    assert sdk_graph_name("local_qwen", "run-1") == "sdk_local_qwen_primary_run-1"
    assert sdk_graph_name("api_gemini_flash", "run-1", purpose="evolution") == (
        "sdk_api_gemini_flash_evolution_run-1"
    )
    assert original_graph_name("local_qwen", "run-1") == "ontology_original_local_qwen_run-1"
    assert original_collection_name("api_gemini_flash", "run-1") == (
        "ontology_chunks_api_gemini_flash_run-1"
    )
    assert sdk_graph_name("local_qwen", "run-1") != sdk_graph_name("local_qwen", "run-2")


def test_generated_run_id_is_valid_for_graph_names():
    run_id = new_run_id()
    assert run_id in sdk_graph_name("local_qwen", run_id)


@pytest.mark.parametrize("bad", ["", "UPPER", "has space", "slash/value"])
def test_invalid_run_id_is_rejected(bad):
    with pytest.raises(ValueError, match="run_id"):
        sdk_graph_name("local_qwen", bad)


def test_response_model_mismatch_fails_closed():
    assert_response_model("api_gemini_flash", "gemini-3.6-flash")
    assert_response_model("local_openai", "gpt-oss-20b", expected_model="gpt-oss-20b")
    with pytest.raises(ValueError, match="provider fallback detected"):
        assert_response_model("api_gemini_flash", "gemini/gemini-3.6-flash")
    with pytest.raises(ValueError, match="provider fallback detected"):
        assert_response_model("local_qwen", "gemini-3.6-flash")


def test_resolve_track_honors_env_model_and_concurrency():
    settings = Settings(
        _env_file=None,
        llm_model="openai/qwen-32b",
        sdk_gemini_model="gemini-3.6-flash-lite",
        sdk_max_concurrency=4,
    )
    local_cfg = resolve_track(ModelTrack.LOCAL_OPENAI, settings)
    assert local_cfg.api_model == "openai/qwen-32b"
    assert local_cfg.sdk_model == "openai/qwen-32b"
    assert local_cfg.max_concurrency == 4

    gemini_cfg = resolve_track(ModelTrack.API_GEMINI_FLASH, settings, max_concurrency=6)
    assert gemini_cfg.api_model == "gemini-3.6-flash-lite"
    assert gemini_cfg.sdk_model == "gemini/gemini-3.6-flash-lite"
    assert gemini_cfg.max_concurrency == 6
