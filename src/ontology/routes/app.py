"""FastAPI surface: /search, /chat, /graph/inspect, /health, /metrics."""

import httpx
from fastapi import FastAPI, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from ontology.adapters.graph import FalkorGraphStore, GraphStats
from ontology.adapters.vector import QdrantVectorStore
from ontology.config import Settings, get_settings
from ontology.exceptions import OntologyError
from ontology.models import ChatRequest, ChatResponse, SearchRequest, SearchResponse
from ontology.retrieval.service import Retriever, format_path
from ontology.routes.metrics import MetricsRegistry


class GraphInspectResponse(BaseModel):
    stats: GraphStats
    entity_id: str | None = None
    paths: list[str] = []


class HealthResponse(BaseModel):
    status: str
    falkordb: bool
    qdrant: bool
    llm: bool


def create_app(
    settings: Settings | None = None,
    *,
    retriever: Retriever | None = None,
    graph: FalkorGraphStore | None = None,
    vector: QdrantVectorStore | None = None,
    metrics: MetricsRegistry | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    retriever = retriever or Retriever(settings)
    graph = graph or FalkorGraphStore(settings)
    vector = vector or QdrantVectorStore(settings)
    metrics = metrics or MetricsRegistry()

    app = FastAPI(title="ontology-poc", version="0.1.0")

    @app.exception_handler(OntologyError)
    async def adapter_failure(request, exc):  # noqa: ANN001
        return JSONResponse(status_code=502, content={"detail": str(exc)})

    @app.post("/search", response_model=SearchResponse)
    def search(request: SearchRequest) -> SearchResponse:
        response = retriever.search(request)
        metrics.record("search", response.mode.value, response.latency_ms, response.abstained)
        return response

    @app.post("/chat", response_model=ChatResponse)
    def chat(request: ChatRequest) -> ChatResponse:
        response = retriever.answer(request)
        metrics.record("chat", response.mode.value, response.latency_ms, response.abstained)
        return response

    @app.get("/graph/inspect", response_model=GraphInspectResponse)
    def graph_inspect(entity_id: str | None = Query(default=None)) -> GraphInspectResponse:
        stats = graph.stats()
        if entity_id is None:
            return GraphInspectResponse(stats=stats)
        paths = graph.traverse([entity_id], settings.graph_max_hops)
        return GraphInspectResponse(
            stats=stats,
            entity_id=entity_id,
            paths=[format_path(path) for path in paths],
        )

    @app.get("/health")
    def health() -> JSONResponse:
        falkordb_ok = _ping_graph(graph)
        qdrant_ok = _ping_vector(vector)
        llm_ok = _ping_llm(settings)
        # The LLM is only needed for /chat, so it never degrades /health.
        status = "ok" if (falkordb_ok and qdrant_ok) else "degraded"
        payload = HealthResponse(status=status, falkordb=falkordb_ok, qdrant=qdrant_ok, llm=llm_ok)
        return JSONResponse(
            status_code=200 if status == "ok" else 503,
            content=payload.model_dump(),
        )

    @app.get("/metrics")
    def metrics_snapshot() -> dict:
        return metrics.snapshot()

    return app


def _ping_graph(graph: FalkorGraphStore) -> bool:
    try:
        graph.stats()
        return True
    except Exception:
        return False


def _ping_vector(vector: QdrantVectorStore) -> bool:
    try:
        return vector.ping()
    except Exception:
        return False


def _ping_llm(settings: Settings) -> bool:
    try:
        response = httpx.get(f"{settings.openai_base_url}/models", timeout=2.0)
        return response.status_code == 200
    except httpx.HTTPError:
        return False
