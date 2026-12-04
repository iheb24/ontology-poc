"""Embedder and reranker interfaces with two backends each.

- `local_onnx`: FastEmbed running in-process (the laptop default).
- `tei_http`: Hugging Face TEI containers over HTTP (servers).

BM25 sparse vectors are computed client-side in BOTH backends, so the
dense/sparse contract is identical no matter where the code runs — the
retrieval code never knows which backend it talks to.

Reranker scores are raw cross-encoder logits; both backends sigmoid-normalize
them into 0..1 so ABSTAIN_SCORE_THRESHOLD means the same thing everywhere.
"""

import math
from typing import Protocol

import httpx
from pydantic import BaseModel

from ontology.config import Settings

DEFAULT_DENSE_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_SPARSE_MODEL = "Qdrant/bm25"
DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-base"


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class DenseSparse(BaseModel):
    """One text as a dense vector plus its client-side BM25 sparse vector."""

    dense: list[float]
    sparse_indices: list[int]
    sparse_values: list[float]


class Embedder(Protocol):
    vector_size: int

    def embed_documents(self, texts: list[str]) -> list[DenseSparse]: ...
    def embed_query(self, text: str) -> DenseSparse: ...


class Reranker(Protocol):
    def rerank(self, query: str, documents: list[str], top_k: int) -> list[tuple[int, float]]: ...


def _combine(
    dense_vectors: list[list[float]],
    sparse_vectors: list[tuple[list[int], list[float]]],
) -> list[DenseSparse]:
    return [
        DenseSparse(dense=dense, sparse_indices=indices, sparse_values=values)
        for dense, (indices, values) in zip(dense_vectors, sparse_vectors, strict=True)
    ]


class BM25SparseEncoder:
    """Client-side BM25 sparse vectors (FastEmbed's Qdrant/bm25), shared by
    every backend so sparse behavior is identical everywhere."""

    def __init__(self, model_name: str = DEFAULT_SPARSE_MODEL, model=None) -> None:
        if model is None:
            from fastembed import SparseTextEmbedding

            model = SparseTextEmbedding(model_name)
        self._model = model

    def encode(self, texts: list[str]) -> list[tuple[list[int], list[float]]]:
        return [
            ([int(i) for i in embedding.indices], [float(v) for v in embedding.values])
            for embedding in self._model.embed(texts)
        ]


class FastEmbedEmbedder:
    """In-process ONNX dense + sparse embeddings (laptop default)."""

    def __init__(self, dense_model=None, sparse_encoder: BM25SparseEncoder | None = None) -> None:
        if dense_model is None:
            from fastembed import TextEmbedding

            dense_model = TextEmbedding(DEFAULT_DENSE_MODEL)
        self._dense = dense_model
        self._sparse = sparse_encoder or BM25SparseEncoder()
        self.vector_size = len(list(self._dense.embed(["probe"]))[0])

    def embed_documents(self, texts: list[str]) -> list[DenseSparse]:
        dense_vectors = [[float(v) for v in vector] for vector in self._dense.embed(texts)]
        return _combine(dense_vectors, self._sparse.encode(texts))

    def embed_query(self, text: str) -> DenseSparse:
        return self.embed_documents([text])[0]


class FastEmbedReranker:
    """In-process ONNX cross-encoder reranker (laptop default)."""

    def __init__(self, model=None) -> None:
        if model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            model = TextCrossEncoder(DEFAULT_RERANK_MODEL)
        self._model = model

    def rerank(self, query: str, documents: list[str], top_k: int) -> list[tuple[int, float]]:
        scores = [_sigmoid(float(score)) for score in self._model.rerank(query, documents)]
        ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)
        return ranked[:top_k]


class TEIEmbedder:
    """Dense embeddings from a TEI container; BM25 sparse stays client-side."""

    def __init__(
        self,
        embed_url: str,
        sparse_encoder: BM25SparseEncoder | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self._url = embed_url.rstrip("/")
        self._sparse = sparse_encoder or BM25SparseEncoder()
        self._client = client or httpx.Client(timeout=30.0)
        self.vector_size = len(self._embed_dense(["probe"])[0])

    def _embed_dense(self, texts: list[str]) -> list[list[float]]:
        response = self._client.post(f"{self._url}/embed", json={"inputs": texts})
        response.raise_for_status()
        return response.json()

    def embed_documents(self, texts: list[str]) -> list[DenseSparse]:
        dense_vectors = [[float(v) for v in vector] for vector in self._embed_dense(texts)]
        return _combine(dense_vectors, self._sparse.encode(texts))

    def embed_query(self, text: str) -> DenseSparse:
        return self.embed_documents([text])[0]


class TEIReranker:
    """Cross-encoder reranking from a TEI container."""

    def __init__(self, rerank_url: str, client: httpx.Client | None = None) -> None:
        self._url = rerank_url.rstrip("/")
        self._client = client or httpx.Client(timeout=30.0)

    def rerank(self, query: str, documents: list[str], top_k: int) -> list[tuple[int, float]]:
        response = self._client.post(
            f"{self._url}/rerank",
            # TEI defaults to raw_scores=false (server-side sigmoid); request raw
            # logits so our single _sigmoid() matches FastEmbedReranker identically.
            json={"query": query, "texts": documents, "raw_scores": True},
        )
        response.raise_for_status()
        scored = [(int(item["index"]), _sigmoid(float(item["score"]))) for item in response.json()]
        return sorted(scored, key=lambda item: item[1], reverse=True)[:top_k]


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedder_backend == "tei_http":
        return TEIEmbedder(settings.embed_tei_url)
    return FastEmbedEmbedder()


def build_reranker(settings: Settings) -> Reranker:
    if settings.reranker_backend == "tei_http":
        return TEIReranker(settings.rerank_tei_url)
    return FastEmbedReranker()
