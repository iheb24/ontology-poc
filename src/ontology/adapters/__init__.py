"""Adapters: one module per external system, each behind a small interface.

Everything swappable lives here and is selected by environment variables
(via `config.Settings`), never by code edits.
"""

from ontology.adapters.embeddings import (
    DenseSparse,
    Embedder,
    FastEmbedEmbedder,
    FastEmbedReranker,
    Reranker,
    TEIEmbedder,
    TEIReranker,
    build_embedder,
    build_reranker,
)
from ontology.adapters.graph import FalkorGraphStore, GraphPath, GraphStats
from ontology.adapters.llm import OpenAICompatibleLLM
from ontology.adapters.vector import QdrantVectorStore

__all__ = [
    "DenseSparse",
    "Embedder",
    "FalkorGraphStore",
    "FastEmbedEmbedder",
    "FastEmbedReranker",
    "GraphPath",
    "GraphStats",
    "OpenAICompatibleLLM",
    "QdrantVectorStore",
    "Reranker",
    "TEIEmbedder",
    "TEIReranker",
    "build_embedder",
    "build_reranker",
]
