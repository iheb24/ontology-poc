"""Unit tests for embedder/reranker backends (models and HTTP mocked)."""

import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ontology.adapters import embeddings
from ontology.config import Settings


class FakeDenseModel:
    def embed(self, texts):
        return iter([[1.0, 2.0, 3.0] for _ in texts])


class FakeSparseModel:
    def embed(self, texts):
        return iter([SimpleNamespace(indices=[1, 2], values=[0.5, 0.5]) for _ in texts])


class FakeCrossEncoder:
    def rerank(self, query, documents):
        return iter([0.1 * i for i in range(len(documents))])


def fake_sparse_encoder():
    return embeddings.BM25SparseEncoder(model=FakeSparseModel())


def fake_tei_client(embed_payload=None, rerank_payload=None):
    client = Mock()
    embed_response = Mock()
    embed_response.json.return_value = embed_payload or [[1.0, 2.0, 3.0]]
    rerank_response = Mock()
    rerank_response.json.return_value = rerank_payload or []
    client.post.side_effect = lambda url, json: (
        embed_response if url.endswith("/embed") else rerank_response
    )
    return client


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class TestFastEmbedBackends:
    def test_embed_documents_returns_dense_and_sparse(self):
        embedder = embeddings.FastEmbedEmbedder(
            dense_model=FakeDenseModel(),
            sparse_encoder=fake_sparse_encoder(),
        )
        assert embedder.vector_size == 3
        result = embedder.embed_documents(["hello world"])
        assert result[0].dense == [1.0, 2.0, 3.0]
        assert result[0].sparse_indices == [1, 2]
        assert result[0].sparse_values == [0.5, 0.5]

    def test_embed_query_wraps_documents(self):
        embedder = embeddings.FastEmbedEmbedder(
            dense_model=FakeDenseModel(),
            sparse_encoder=fake_sparse_encoder(),
        )
        assert embedder.embed_query("hello").dense == [1.0, 2.0, 3.0]

    def test_rerank_orders_by_score_descending(self):
        reranker = embeddings.FastEmbedReranker(model=FakeCrossEncoder())
        ranked = reranker.rerank("q", ["a", "b", "c"], top_k=2)
        assert ranked[0][0] == 2 and ranked[0][1] == pytest.approx(sigmoid(0.2))
        assert ranked[1][0] == 1 and ranked[1][1] == pytest.approx(sigmoid(0.1))


class TestTEIBackends:
    def test_dense_comes_from_http_and_sparse_stays_client_side(self):
        client = fake_tei_client(embed_payload=[[4.0, 5.0]])
        embedder = embeddings.TEIEmbedder(
            "http://tei:80",
            sparse_encoder=fake_sparse_encoder(),
            client=client,
        )
        assert embedder.vector_size == 2
        result = embedder.embed_documents(["hello"])
        assert result[0].dense == [4.0, 5.0]
        assert result[0].sparse_indices == [1, 2]
        assert client.post.call_args_list[-1].args[0] == "http://tei:80/embed"

    def test_rerank_uses_http(self):
        client = fake_tei_client(
            rerank_payload=[{"index": 0, "score": 0.5}, {"index": 1, "score": 0.9}]
        )
        reranker = embeddings.TEIReranker("http://tei:80", client=client)
        ranked = reranker.rerank("q", ["a", "b"], top_k=1)
        assert ranked[0][0] == 1 and ranked[0][1] == pytest.approx(sigmoid(0.9))
        assert client.post.call_args.args[0] == "http://tei:80/rerank"
        assert client.post.call_args.kwargs["json"]["raw_scores"] is True


class TestFactories:
    def test_tei_embedder_selected_by_settings(self, monkeypatch):
        sentinel = object()
        monkeypatch.setattr(embeddings, "TEIEmbedder", lambda url: sentinel)
        settings = Settings(_env_file=None, embedder_backend="tei_http", embed_tei_url="http://t")
        assert embeddings.build_embedder(settings) is sentinel

    def test_local_onnx_embedder_is_the_default(self, monkeypatch):
        sentinel = object()
        monkeypatch.setattr(embeddings, "FastEmbedEmbedder", lambda: sentinel)
        assert embeddings.build_embedder(Settings(_env_file=None)) is sentinel

    def test_tei_reranker_selected_by_settings(self, monkeypatch):
        sentinel = object()
        monkeypatch.setattr(embeddings, "TEIReranker", lambda url: sentinel)
        settings = Settings(_env_file=None, reranker_backend="tei_http", rerank_tei_url="http://t")
        assert embeddings.build_reranker(settings) is sentinel
