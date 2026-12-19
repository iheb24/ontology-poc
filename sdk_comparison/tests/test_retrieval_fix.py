import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from graphrag_sdk.core.context import Context

from ontology.sdk_comparison.retrieval_fix import GraphBoostedMultiPathRetrieval


def test_graph_boosted_multipath_promotes_hop2_chunk_and_preserves_raw_score():
    reranker = Mock()

    def fake_rerank(query, docs, top_k):
        # 2-hop chunk slightly trails distractor-0 raw (0.74 vs 0.77) without boost;
        # with graph_boost=0.50 it climbs above the distractor.
        scores = []
        for idx, doc in enumerate(docs):
            if "Payments team owns Checkout" in doc:
                scores.append((idx, 0.74))
            elif "Session Cache depends" in doc:
                scores.append((idx, 0.78))
            else:
                scores.append((idx, 0.77))
        scores.sort(key=lambda item: item[1], reverse=True)
        return scores[:top_k]

    reranker.rerank.side_effect = fake_rerank

    graph_store = Mock()

    async def fake_query_raw(cypher, params=None):
        if "e.name) = toLower(kw)" in cypher:
            return SimpleNamespace(
                result_set=[["session_cache__component", "Session Cache", "Session cache comp"]]
            )
        if "-[:RELATES]-(:__Entity__)-[:MENTIONED_IN]->(c:Chunk)" in cypher:
            return SimpleNamespace(result_set=[["c-2hop"]])
        if "MATCH (:__Entity__ {id: eid})-[:MENTIONED_IN]->(c:Chunk)" in cypher:
            return SimpleNamespace(result_set=[["c-1hop"]])
        if "MATCH (e:__Entity__ {id: eid})-[:MENTIONED_IN]->(c:Chunk)" in cypher:
            return SimpleNamespace(
                result_set=[
                    ["session_cache__component", "c-1hop", "Session Cache depends on Redis"]
                ]
            )
        if "MATCH (e:__Entity__ {id: eid})-[:RELATES]-(neighbor:__Entity__)" in cypher:
            return SimpleNamespace(result_set=[["c-2hop", "Payments team owns Checkout"]])
        if "MATCH (a:__Entity__ {id: eid})-[r:RELATES]-(b:__Entity__)" in cypher:
            return SimpleNamespace(result_set=[])
        if "RETURN e.id, [k IN keys(e)" in cypher:
            return SimpleNamespace(result_set=[])
        if "WHERE d.id CONTAINS '__pending__'" in cypher:
            return SimpleNamespace(result_set=[])
        if "MATCH (d:Document)-[:PART_OF]->(c:Chunk {id: cid})" in cypher:
            return SimpleNamespace(
                result_set=[
                    ["c-vec", "corpus/other.md"],
                    ["c-1hop", "corpus/adr-001.md"],
                    ["c-2hop", "corpus/service-checkout.md"],
                ]
            )
        return SimpleNamespace(result_set=[])

    graph_store.query_raw = AsyncMock(side_effect=fake_query_raw)

    vector_store = Mock()
    vector_store.search_relationships = AsyncMock(return_value=[])
    vector_store.fulltext_search_entities = AsyncMock(return_value=[])
    vector_store.fulltext_search_chunks = AsyncMock(return_value=[])
    vector_store.search_chunks = AsyncMock(
        return_value=[
            {"id": "c-vec", "text": "Unrelated top vector chunk", "score": 0.91},
            {"id": "c-1hop", "text": "Session Cache depends on Redis", "score": 0.85},
        ]
    )

    embedder = Mock()
    embedder.aembed_query = AsyncMock(return_value=[0.1] * 384)
    llm = Mock()
    llm.ainvoke = AsyncMock(return_value=SimpleNamespace(content="Session Cache"))

    strategy = GraphBoostedMultiPathRetrieval(
        graph_store=graph_store,
        vector_store=vector_store,
        embedder=embedder,
        llm=llm,
        reranker=reranker,
        graph_boost=0.50,
        graph_provenance_boost=0.60,
        chunk_top_k=2,
    )

    result = asyncio.run(strategy.search("Which team owns Checkout?", Context()))
    chunks = result.metadata["provenance"]["chunks"]
    assert [c["id"] for c in chunks] == ["c-1hop", "c-2hop"]
    assert result.metadata["provenance"]["raw_top_score"] == 0.78
    assert result.metadata["provenance"]["two_hop_chunk_ids"] == ["c-2hop"]
