"""Domain models shared by ingestion, retrieval, and the API."""

from enum import StrEnum

from pydantic import BaseModel, Field


class RetrievalMode(StrEnum):
    """The A/B switch: hybrid vector search with or without the graph."""

    HYBRID = "hybrid"
    ONTOLOGY_GRAPH = "ontology_graph"


class Chunk(BaseModel):
    """A retrievable passage. `id` is uuid5(f"{source_uri}#{index}"),
    assigned at ingestion so re-ingesting a document reproduces its IDs."""

    id: str
    source_uri: str
    index: int = Field(ge=0)
    heading_path: str = ""
    text: str = Field(min_length=1)
    entity_ids: list[str] = []


class ScoredPassage(BaseModel):
    """A chunk plus its final reranked score."""

    chunk: Chunk
    score: float


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    mode: RetrievalMode = RetrievalMode.ONTOLOGY_GRAPH
    top_k: int | None = Field(default=None, ge=1, le=100)


class SearchResponse(BaseModel):
    query: str
    mode: RetrievalMode
    passages: list[ScoredPassage] = []
    graph_paths: list[str] = []
    latency_ms: dict[str, float] = {}
    abstained: bool = False


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    mode: RetrievalMode = RetrievalMode.ONTOLOGY_GRAPH


class ChatResponse(BaseModel):
    answer: str
    mode: RetrievalMode
    citations: list[str] = []
    abstained: bool = False
    latency_ms: dict[str, float] = {}
