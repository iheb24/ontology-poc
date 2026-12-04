"""Unit tests for the retrieval pipeline (stores, embedder, reranker, LLM mocked)."""

from unittest.mock import Mock

import pytest

from ontology.adapters.embeddings import DenseSparse
from ontology.adapters.graph import GraphPath
from ontology.config import Settings
from ontology.models import (
    ChatRequest,
    Chunk,
    RetrievalMode,
    ScoredPassage,
    SearchRequest,
)
from ontology.retrieval.service import Retriever, _logit_boost, format_path

GRAPH_QUERY = "what did the cache decision affect?"


def make_chunk(source: str, index: int, text: str, entity_ids: list[str] | None = None) -> Chunk:
    return Chunk(
        id=f"{source}#{index}",
        source_uri=source,
        index=index,
        text=text,
        entity_ids=entity_ids or [],
    )


def make_passages() -> list[ScoredPassage]:
    return [
        ScoredPassage(chunk=make_chunk("corpus/adr-001.md", 0, "the cache decision"), score=0.4),
        ScoredPassage(
            chunk=make_chunk("corpus/service-checkout.md", 2, "checkout deps"), score=0.3
        ),
    ]


def make_graph_path() -> GraphPath:
    return GraphPath(
        entities=["decision:adr-001", "component:session-cache"],
        predicates=["affects"],
        chunk_ids=["c1"],
        source_uris=["corpus/adr-001.md"],
        directions=[True],
    )


def make_retriever(
    hits=None,
    reranked=None,
    provenance_hits=None,
    graph_entities=None,
    paths=None,
    path_scores=None,
    bridge_reranked=None,
):
    settings = Settings(_env_file=None)
    graph = Mock()
    graph.list_entities.return_value = graph_entities if graph_entities is not None else []
    graph.traverse.return_value = paths if paths is not None else [make_graph_path()]
    vector = Mock()
    vector.get_by_ids.return_value = provenance_hits if provenance_hits is not None else []
    vector.query.return_value = hits if hits is not None else make_passages()
    embedder = Mock()
    embedder.embed_query.return_value = DenseSparse(
        dense=[0.1], sparse_indices=[1], sparse_values=[1.0]
    )

    def _rerank_side_effect(query, documents, top_k):
        if documents and "\n\n" not in documents[0]:
            if path_scores is not None:
                return path_scores[:top_k]
            return [(i, 0.9) for i in range(min(top_k, len(documents)))]
        if " (" in query:
            if bridge_reranked is not None:
                return bridge_reranked[:top_k]
            return [(i, 0.1) for i in range(min(top_k, len(documents)))]
        return reranked if reranked is not None else [(0, 0.9), (1, 0.4)]

    reranker = Mock()
    reranker.rerank.side_effect = _rerank_side_effect
    llm = Mock()
    llm.chat.return_value = "ADR-001 did it [corpus/adr-001.md#0]."
    retriever = Retriever(
        settings, graph=graph, vector=vector, embedder=embedder, reranker=reranker, llm=llm
    )
    return retriever, graph, vector, reranker, llm


class TestHybridMode:
    def test_skips_the_graph_entirely(self):
        retriever, graph, vector, _, _ = make_retriever()
        response = retriever.search(SearchRequest(query="what owns checkout?", mode="hybrid"))
        graph.traverse.assert_not_called()
        assert vector.query.call_count == 1
        assert vector.query.call_args.kwargs.get("entity_ids") is None
        assert response.graph_paths == []
        assert not response.abstained
        assert "graph" not in response.latency_ms
        assert {"embed", "search", "rerank", "total"} <= set(response.latency_ms)


class TestOntologyGraphMode:
    def test_filtered_recall_runs_alongside_unfiltered(self):
        retriever, graph, vector, _, _ = make_retriever()
        response = retriever.search(SearchRequest(query=GRAPH_QUERY))
        graph.traverse.assert_called_once_with(["decision:adr-001"], 2)
        vector.get_by_ids.assert_called_once_with(["c1"])
        assert vector.query.call_count == 2
        filtered_call = vector.query.call_args_list[0].kwargs
        assert filtered_call["entity_ids"] == ["component:session-cache", "decision:adr-001"]
        assert vector.query.call_args_list[1].kwargs.get("entity_ids") is None
        assert response.graph_paths == ["decision:adr-001 -[affects]-> component:session-cache"]
        assert response.passages[0].score == 0.9
        assert {"link", "graph", "embed", "search", "rerank", "total"} <= set(response.latency_ms)

    def test_unlinked_question_behaves_like_hybrid(self):
        retriever, graph, vector, _, _ = make_retriever()
        response = retriever.search(SearchRequest(query="zzz nothing links here"))
        graph.traverse.assert_not_called()
        assert vector.query.call_count == 1
        assert vector.query.call_args.kwargs.get("entity_ids") is None
        assert response.graph_paths == []

    def test_empty_filtered_result_still_has_unfiltered_recall(self):
        retriever, _, vector, _, _ = make_retriever()
        vector.query.side_effect = [[], make_passages()]
        response = retriever.search(SearchRequest(query=GRAPH_QUERY))
        assert vector.query.call_count == 2
        assert not response.abstained

    def test_connected_chunks_get_score_boost(self):
        hits = [
            ScoredPassage(chunk=make_chunk("a.md", 0, "plain chunk"), score=0.0),
            ScoredPassage(
                chunk=make_chunk("b.md", 0, "graph chunk", ["component:session-cache"]),
                score=0.0,
            ),
        ]
        # reranker prefers a.md (0.6 vs 0.55); log-odds boost (0.25) flips b.md to ~0.611
        retriever, _, _, _, _ = make_retriever(hits=hits, reranked=[(0, 0.6), (1, 0.55)])
        response = retriever.search(SearchRequest(query=GRAPH_QUERY))
        assert response.passages[0].chunk.id == "b.md#0"
        assert response.passages[0].score == pytest.approx(_logit_boost(0.55, 0.25))
        assert response.passages[1].chunk.id == "a.md#0"

    def test_boost_stays_strictly_below_one_without_saturating_high_scores(self):
        prov_chunk = Chunk(
            id="c1",
            source_uri="corpus/hop2.md",
            index=1,
            text="provenance chunk",
            entity_ids=["component:session-cache"],
        )
        hits = [
            ScoredPassage(chunk=make_chunk("single.md", 0, "exact match"), score=0.0),
            ScoredPassage(
                chunk=make_chunk("hop.md", 0, "hop chunk", ["component:session-cache"]),
                score=0.0,
            ),
        ]
        # single.md (0.985) stays ahead of boosted provenance c1 (0.77 -> ~0.833),
        # and hop.md (0.95) stays strictly < 1.0 instead of saturating into a 1.0 tie.
        retriever, _, _, _, _ = make_retriever(
            hits=hits,
            provenance_hits=[ScoredPassage(chunk=prov_chunk, score=0.0)],
            reranked=[(1, 0.985), (2, 0.95), (0, 0.77)],
        )
        response = retriever.search(SearchRequest(query=GRAPH_QUERY))
        assert [p.chunk.id for p in response.passages] == ["single.md#0", "hop.md#0", "c1"]
        assert response.passages[1].score == pytest.approx(_logit_boost(0.95, 0.25))
        assert response.passages[1].score < 1.0

    def test_provenance_chunks_enter_reranking_and_boost_before_top_k_cutoff(self):
        unfiltered = [ScoredPassage(chunk=make_chunk("plain.md", 0, "plain"), score=0.0)]
        prov_chunk = Chunk(
            id="c1",
            source_uri="corpus/hop2.md",
            index=1,
            text="second hop provenance",
            entity_ids=["component:session-cache"],
        )
        provenance = [ScoredPassage(chunk=prov_chunk, score=0.0)]
        # Reranker scores plain.md=0.55 and provenance c1=0.50; after log-odds
        # delta 0.40, c1 reaches ~0.599 and wins the top_k=1 slot.
        retriever, _, _, reranker, _ = make_retriever(
            hits=unfiltered,
            provenance_hits=provenance,
            reranked=[(1, 0.55), (0, 0.50)],
        )
        response = retriever.search(SearchRequest(query=GRAPH_QUERY, top_k=1))
        chunk_rerank_calls = [
            call for call in reranker.rerank.call_args_list if "\n\n" in call.args[1][0]
        ]
        assert chunk_rerank_calls[0].args[2] == 2
        assert len(response.passages) == 1
        assert response.passages[0].chunk.id == "c1"
        assert response.passages[0].score == pytest.approx(_logit_boost(0.50, 0.40))

    def test_seed_only_chunks_are_not_boosted(self):
        hits = [
            ScoredPassage(
                chunk=make_chunk("seed.md", 0, "seed only", ["decision:adr-001"]),
                score=0.0,
            ),
            ScoredPassage(
                chunk=make_chunk("hop.md", 0, "hop entity", ["component:session-cache"]),
                score=0.0,
            ),
        ]
        retriever, _, _, _, _ = make_retriever(hits=hits, reranked=[(0, 0.5), (1, 0.48)])
        response = retriever.search(SearchRequest(query=GRAPH_QUERY))
        by_id = {p.chunk.id: p.score for p in response.passages}
        assert by_id["seed.md#0"] == pytest.approx(0.5)
        assert by_id["hop.md#0"] == pytest.approx(_logit_boost(0.48, 0.25))

    def test_abstention_uses_raw_score_before_graph_boost(self):
        prov_chunk = Chunk(
            id="c1",
            source_uri="corpus/hop2.md",
            index=1,
            text="unrelated provenance",
            entity_ids=["component:session-cache"],
        )
        # Raw score 0.04 < 0.05 threshold, even though _logit_boost(0.04, 0.40) >= 0.05.
        retriever, _, _, _, _ = make_retriever(
            hits=[],
            provenance_hits=[ScoredPassage(chunk=prov_chunk, score=0.0)],
            reranked=[(0, 0.04)],
        )
        response = retriever.search(SearchRequest(query=GRAPH_QUERY))
        assert response.abstained
        assert response.passages == []

    def test_dynamic_graph_entities_enable_linking(self):
        retriever, graph, _, _, _ = make_retriever(
            graph_entities=[("service:billing-api", "Billing API")]
        )
        retriever.search(SearchRequest(query="who owns Billing API?"))
        graph.traverse.assert_called_once_with(["service:billing-api"], 2)

    def test_path_gating_skips_bridge_when_no_path_is_relevant(self):
        retriever, _, vector, reranker, _ = make_retriever(path_scores=[(0, 0.10)])
        response = retriever.search(SearchRequest(query=GRAPH_QUERY))
        vector.get_by_ids.assert_not_called()
        # No expanded-query rerank call happens when paths fall below threshold.
        assert all(" (" not in call.args[0] for call in reranker.rerank.call_args_list)
        assert response.passages[0].score == 0.9

    def test_bridge_rescore_lifts_low_raw_hop2_chunk_without_overtaking_rank1(self):
        hop2_path = GraphPath(
            entities=["component:pricing-engine", "service:checkout", "team:payments"],
            predicates=["depends_on", "owns"],
            chunk_ids=["hop1", "hop2"],
            source_uris=["corpus/service-checkout.md", "corpus/service-checkout.md"],
            directions=[False, False],
        )
        single_hop = ScoredPassage(
            chunk=make_chunk("single.md", 0, "exact single hop match"), score=0.0
        )
        hop2_chunk = Chunk(
            id="hop2",
            source_uri="corpus/service-checkout.md",
            index=0,
            text="Checkout owner Payments team",
            entity_ids=["service:checkout", "team:payments"],
        )
        retriever, _, _, reranker, _ = make_retriever(
            hits=[single_hop],
            provenance_hits=[ScoredPassage(chunk=hop2_chunk, score=0.0)],
            graph_entities=[
                ("component:pricing-engine", "Pricing Engine"),
                ("service:checkout", "Checkout"),
                ("team:payments", "Payments"),
            ],
            paths=[hop2_path],
            path_scores=[(0, 0.80)],
            reranked=[(1, 0.98), (0, 0.03)],
            bridge_reranked=[(0, 1.0)],
        )
        response = retriever.search(
            SearchRequest(
                query="If the Pricing Engine fails, which service is impacted and who owns it?"
            )
        )
        expanded_calls = [call for call in reranker.rerank.call_args_list if " (" in call.args[0]]
        assert len(expanded_calls) == 1
        assert "Checkout" in expanded_calls[0].args[0]
        assert "Payments" in expanded_calls[0].args[0]
        # single.md (0.98) keeps rank 1; hop2 lifts from 0.03 -> 0.85 -> logit_boost < 0.98
        assert [p.chunk.id for p in response.passages] == ["single.md#0", "hop2"]
        assert response.passages[1].score == pytest.approx(_logit_boost(0.85, 0.40))
        assert response.passages[1].score < 0.98

    def test_out_of_scope_abstention_skips_bridge_rescoring(self):
        prov_chunk = Chunk(
            id="c1",
            source_uri="corpus/hop2.md",
            index=1,
            text="unrelated provenance",
            entity_ids=["component:session-cache"],
        )
        retriever, _, _, reranker, _ = make_retriever(
            hits=[],
            provenance_hits=[ScoredPassage(chunk=prov_chunk, score=0.0)],
            reranked=[(0, 0.04)],
            bridge_reranked=[(0, 0.99)],
        )
        response = retriever.search(SearchRequest(query=GRAPH_QUERY))
        assert response.abstained
        assert response.passages == []
        assert all(" (" not in call.args[0] for call in reranker.rerank.call_args_list)


class TestRerankAndAbstain:
    def test_duplicate_chunks_are_deduped_before_rerank(self):
        retriever, _, _, reranker, _ = make_retriever(hits=make_passages() + make_passages())
        retriever.search(SearchRequest(query="q", mode=RetrievalMode.HYBRID))
        documents = reranker.rerank.call_args.args[1]
        assert len(documents) == 2

    def test_low_scores_abstain(self):
        retriever, _, _, _, _ = make_retriever(reranked=[(0, 0.01)])
        response = retriever.search(SearchRequest(query="cache decision?", mode="hybrid"))
        assert response.abstained
        assert response.passages == []


class TestChat:
    def test_answer_cites_passages_and_includes_graph_paths(self):
        retriever, _, _, _, llm = make_retriever()
        response = retriever.answer(ChatRequest(message=GRAPH_QUERY))
        assert response.answer == "ADR-001 did it [corpus/adr-001.md#0]."
        assert response.citations == ["corpus/adr-001.md#0", "corpus/service-checkout.md#2"]
        assert "Graph paths" in llm.chat.call_args.kwargs["message"]
        assert "answer" in response.latency_ms

    def test_abstains_when_search_abstains(self):
        retriever, _, _, _, llm = make_retriever(reranked=[(0, 0.01)])
        response = retriever.answer(ChatRequest(message="totally unrelated"))
        assert response.abstained
        llm.chat.assert_not_called()


class TestFormatPath:
    def test_serialization_preserves_direction(self):
        path = GraphPath(
            entities=["a", "b", "c"],
            predicates=["p1", "p2"],
            chunk_ids=[],
            source_uris=[],
            directions=[True, False],
        )
        assert format_path(path) == "a -[p1]-> b <-[p2]- c"

    def test_unknown_direction_uses_undirected_notation(self):
        path = GraphPath(entities=["a", "b"], predicates=["p"], chunk_ids=[], source_uris=[])
        assert format_path(path) == "a -[p]- b"

    def test_empty_path(self):
        assert (
            format_path(GraphPath(entities=[], predicates=[], chunk_ids=[], source_uris=[])) == ""
        )
