"""Unit tests for the HTTP routes (retriever and stores mocked)."""

from unittest.mock import Mock

from fastapi.testclient import TestClient

from ontology.adapters.graph import GraphPath, GraphStats
from ontology.config import Settings
from ontology.exceptions import AdapterError
from ontology.models import ChatResponse, RetrievalMode, SearchResponse
from ontology.routes.app import create_app
from ontology.routes.metrics import MetricsRegistry


def make_client():
    settings = Settings(_env_file=None)
    retriever = Mock()
    retriever.search.return_value = SearchResponse(
        query="q", mode=RetrievalMode.ONTOLOGY_GRAPH, latency_ms={"total": 1.0}
    )
    retriever.answer.return_value = ChatResponse(
        answer="an answer", mode=RetrievalMode.HYBRID, citations=["corpus/adr-001.md#0"]
    )
    graph = Mock()
    graph.stats.return_value = GraphStats(node_count=2, edge_count=1, nodes_by_type={"team": 1})
    graph.traverse.return_value = [
        GraphPath(
            entities=["a", "b"],
            predicates=["owns"],
            chunk_ids=[],
            source_uris=[],
            directions=[True],
        )
    ]
    vector = Mock()
    vector.ping.return_value = True
    metrics = MetricsRegistry()
    app = create_app(settings, retriever=retriever, graph=graph, vector=vector, metrics=metrics)
    return TestClient(app), retriever, graph, metrics


class TestHealth:
    def test_ok_when_stores_answer(self):
        client, _, _, _ = make_client()
        response = client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["falkordb"] and body["qdrant"]

    def test_degraded_when_a_store_is_down(self):
        client, _, graph, _ = make_client()
        graph.stats.side_effect = ConnectionError("refused")
        response = client.get("/health")
        assert response.status_code == 503
        assert response.json()["status"] == "degraded"


class TestSearch:
    def test_search_round_trip(self):
        client, retriever, _, _ = make_client()
        response = client.post("/search", json={"query": "q", "mode": "ontology_graph"})
        assert response.status_code == 200
        assert response.json()["mode"] == "ontology_graph"

    def test_empty_query_is_rejected(self):
        client, _, _, _ = make_client()
        assert client.post("/search", json={"query": ""}).status_code == 422

    def test_adapter_errors_become_502(self):
        client, retriever, _, _ = make_client()
        retriever.search.side_effect = AdapterError("store unreachable")
        assert client.post("/search", json={"query": "q"}).status_code == 502


class TestChat:
    def test_chat_round_trip(self):
        client, _, _, _ = make_client()
        response = client.post("/chat", json={"message": "hi", "mode": "hybrid"})
        assert response.status_code == 200
        assert response.json()["citations"] == ["corpus/adr-001.md#0"]


class TestGraphInspect:
    def test_without_entity_returns_stats(self):
        client, _, _, _ = make_client()
        body = client.get("/graph/inspect").json()
        assert body["stats"]["node_count"] == 2
        assert body["paths"] == []

    def test_with_entity_returns_serialized_paths(self):
        client, _, graph, _ = make_client()
        body = client.get("/graph/inspect", params={"entity_id": "team:payments"}).json()
        graph.traverse.assert_called_once_with(["team:payments"], 2)
        assert body["paths"] == ["a -[owns]-> b"]


class TestMetrics:
    def test_requests_and_latency_are_recorded(self):
        client, _, _, _ = make_client()
        client.post("/search", json={"query": "q"})
        client.post("/chat", json={"message": "hi"})
        snapshot = client.get("/metrics").json()
        assert snapshot["requests_total"] == 2
        assert snapshot["by_endpoint"] == {"search": 1, "chat": 1}
        assert snapshot["by_mode"] == {"ontology_graph": 1, "hybrid": 1}
        assert "total" in snapshot["stage_latency_ms_avg"]
