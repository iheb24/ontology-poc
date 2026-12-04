"""Unit tests for the shared domain models."""

import pytest
from pydantic import ValidationError

from ontology.models import (
    ChatRequest,
    ChatResponse,
    Chunk,
    RetrievalMode,
    ScoredPassage,
    SearchRequest,
    SearchResponse,
)


def make_chunk() -> Chunk:
    return Chunk(
        id="00000000-0000-5000-8000-000000000000",
        source_uri="corpus/adr-001.md",
        index=0,
        heading_path="ADR-001 > Context",
        text="The session cache moved from local memory to Redis.",
        entity_ids=["component:session-cache"],
    )


class TestRetrievalMode:
    def test_values_match_the_api_contract(self):
        assert RetrievalMode.HYBRID == "hybrid"
        assert RetrievalMode.ONTOLOGY_GRAPH == "ontology_graph"


class TestSearchRequest:
    def test_defaults_to_ontology_graph_mode(self):
        assert SearchRequest(query="q").mode is RetrievalMode.ONTOLOGY_GRAPH

    def test_rejects_empty_query(self):
        with pytest.raises(ValidationError):
            SearchRequest(query="")

    def test_top_k_is_bounded(self):
        with pytest.raises(ValidationError):
            SearchRequest(query="q", top_k=0)

    def test_mode_parses_from_plain_string(self):
        assert SearchRequest(query="q", mode="hybrid").mode is RetrievalMode.HYBRID


class TestPassagesAndResponses:
    def test_scored_passage_assembles(self):
        passage = ScoredPassage(chunk=make_chunk(), score=0.42)
        assert passage.chunk.entity_ids == ["component:session-cache"]

    def test_search_response_defaults(self):
        response = SearchResponse(query="q", mode=RetrievalMode.HYBRID)
        assert response.passages == []
        assert response.abstained is False

    def test_chunk_requires_text(self):
        with pytest.raises(ValidationError):
            Chunk(id="x", source_uri="s", index=0, text="")


class TestChat:
    def test_request_defaults_to_ontology_graph_mode(self):
        assert ChatRequest(message="hi").mode is RetrievalMode.ONTOLOGY_GRAPH

    def test_response_carries_citations(self):
        response = ChatResponse(
            answer="The cache decision caused it [corpus/adr-001.md#0].",
            mode=RetrievalMode.ONTOLOGY_GRAPH,
            citations=["corpus/adr-001.md#0"],
        )
        assert response.citations == ["corpus/adr-001.md#0"]
