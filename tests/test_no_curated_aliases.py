from unittest.mock import Mock

from ontology.config import Settings
from ontology.ingest.extractor import (
    ExtractionResult,
    ExtractedEntity,
    ExtractedTriple,
    resolve_extraction,
)
from ontology.models import Chunk, RetrievalMode, SearchRequest
from ontology.ontology.types import EntityType, Predicate
from ontology.retrieval.service import Retriever


def test_resolve_extraction_respects_use_curated_aliases_toggle():
    chunk = Chunk(
        id="c1",
        source_uri="corpus/service-checkout.md",
        index=0,
        text="Checkout service depends on Session Cache.",
    )
    extracted = ExtractionResult(
        entities=[
            ExtractedEntity(type=EntityType.SERVICE, name="Checkout service"),
            ExtractedEntity(type=EntityType.COMPONENT, name="Session Cache"),
        ],
        triples=[
            ExtractedTriple(
                subject="Checkout service",
                predicate=Predicate.DEPENDS_ON,
                object="Session Cache",
            )
        ],
    )

    with_aliases = resolve_extraction(extracted, chunk, use_curated_aliases=True)
    without_aliases = resolve_extraction(extracted, chunk, use_curated_aliases=False)

    assert "service:checkout" in with_aliases.entity_ids
    assert "service:checkout-service" in without_aliases.entity_ids
    assert "service:checkout" not in without_aliases.entity_ids


def test_retriever_skips_static_aliases_when_disabled():
    settings = Settings(_env_file=None)
    graph = Mock()
    graph.list_entities.return_value = [("decision:adr-001", "ADR-001")]
    graph.traverse.return_value = []
    vector = Mock()
    vector.query.return_value = []
    embedder = Mock()
    embedder.embed_query.return_value = Mock(
        dense=[0.1] * 384, sparse_indices=[1], sparse_values=[1.0]
    )
    reranker = Mock()
    reranker.rerank.return_value = []

    no_alias = Retriever(
        settings,
        graph=graph,
        vector=vector,
        embedder=embedder,
        reranker=reranker,
        llm=Mock(),
        use_curated_aliases=False,
    )
    no_alias.search(
        SearchRequest(
            query="Which incident was caused by the cache decision?",
            mode=RetrievalMode.ONTOLOGY_GRAPH,
        )
    )
    graph.traverse.assert_not_called()

    with_alias = Retriever(
        settings,
        graph=graph,
        vector=vector,
        embedder=embedder,
        reranker=reranker,
        llm=Mock(),
        use_curated_aliases=True,
    )
    with_alias.search(
        SearchRequest(
            query="Which incident was caused by the cache decision?",
            mode=RetrievalMode.ONTOLOGY_GRAPH,
        )
    )
    graph.traverse.assert_called_once_with(["decision:adr-001"], settings.graph_max_hops)
