"""Runtime configuration — the only place in the codebase that reads the
environment. Variable names match the .env example files exactly."""

from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All knobs are env-driven; later env files win, real env vars beat both."""

    model_config = SettingsConfigDict(
        env_file=(".env", ".env.local"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM endpoint (any OpenAI-compatible server)
    openai_base_url: str = "http://localhost:8000/v1"
    openai_api_key: str = "not-needed-local"
    llm_model: str = "mlx-community/Qwen3-14B-4bit"
    gemini_api_key: SecretStr | None = None
    sdk_gemini_model: str = "gemini-3.6-flash"
    sdk_max_concurrency: int | None = None
    sdk_disable_qwen_thinking: bool = True

    # FalkorDB (graph store)
    falkordb_host: str = "localhost"
    falkordb_port: int = 6379
    falkordb_password: str = ""
    falkordb_graph_name: str = "ontology"

    # Qdrant (vector store)
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection: str = "ontology_chunks"

    # Embeddings / reranker backends
    embedder_backend: Literal["local_onnx", "tei_http"] = "local_onnx"
    reranker_backend: Literal["local_onnx", "tei_http"] = "local_onnx"
    embed_tei_url: str = "http://localhost:8081"
    rerank_tei_url: str = "http://localhost:8082"

    # Retrieval tuning
    graph_max_hops: int = 2
    rerank_candidates: int = 40
    top_k: int = 8
    # Log-odds boost for chunks mentioning hop-discovered entities.
    graph_boost: float = 0.25
    # Stronger log-odds boost for chunks that directly justified traversed graph edges.
    graph_provenance_boost: float = 0.40
    # Minimum cross-encoder score for a graph path to activate hop-2 bridge expansion.
    graph_path_threshold: float = 0.25
    # Max relevant graph paths used for bridge-entity expansion.
    graph_bridge_max_paths: int = 5
    # Weight on expanded-query scores so hop-2 bridges lift into top-5 without
    # overtaking >=0.95 single-hop rank-1 matches.
    graph_bridge_weight: float = 0.85
    # Calibrated against bge-reranker-base's sigmoid-score distribution on the
    # seed corpus (relevant ≈ 0.1–0.45, junk ≈ 0.005–0.04); re-tune in Phase 5.
    abstain_score_threshold: float = 0.05

    # API service (binds localhost by default — never a public interface)
    api_host: str = "127.0.0.1"
    api_port: int = 8080


@lru_cache
def get_settings() -> Settings:
    return Settings()
