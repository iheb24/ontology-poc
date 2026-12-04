"""Unit tests for Settings: defaults, env overrides, backend validation."""

import pytest
from pydantic import ValidationError

from ontology.config import Settings


def test_defaults_match_the_local_dev_path():
    settings = Settings(_env_file=None)
    assert settings.falkordb_port == 6379
    assert settings.qdrant_collection == "ontology_chunks"
    assert settings.embedder_backend == "local_onnx"
    assert settings.reranker_backend == "local_onnx"
    assert settings.graph_max_hops == 2


def test_env_vars_override_defaults(monkeypatch):
    monkeypatch.setenv("FALKORDB_PORT", "6399")
    monkeypatch.setenv("EMBEDDER_BACKEND", "tei_http")
    settings = Settings(_env_file=None)
    assert settings.falkordb_port == 6399
    assert settings.embedder_backend == "tei_http"


def test_unknown_backend_is_rejected(monkeypatch):
    monkeypatch.setenv("EMBEDDER_BACKEND", "bogus")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
