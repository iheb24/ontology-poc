"""Unit tests for the Qdrant vector adapter (mocked client)."""

from unittest.mock import Mock

import pytest

from ontology.adapters.embeddings import DenseSparse
from ontology.adapters.vector import QdrantVectorStore
from ontology.config import Settings
from ontology.models import Chunk


def make_store():
    client = Mock()
    settings = Settings(_env_file=None, qdrant_collection="test_collection")
    return QdrantVectorStore(settings, client=client), client


def make_chunk() -> Chunk:
    return Chunk(
        id="00000000-0000-5000-8000-000000000000",
        source_uri="corpus/adr-001.md",
        index=0,
        heading_path="ADR-001",
        text="The session cache moved to Redis.",
        entity_ids=["component:session-cache"],
    )


def make_vector() -> DenseSparse:
    return DenseSparse(dense=[0.1, 0.2, 0.3], sparse_indices=[1, 2], sparse_values=[0.5, 0.5])


class TestEnsureCollection:
    def test_creates_named_vectors_and_payload_index(self):
        store, client = make_store()
        client.collection_exists.return_value = False
        store.ensure_collection(vector_size=384)
        create_kwargs = client.create_collection.call_args.kwargs
        assert create_kwargs["vectors_config"]["dense"].size == 384
        assert "sparse" in create_kwargs["sparse_vectors_config"]
        index_kwargs = client.create_payload_index.call_args.kwargs
        assert index_kwargs["field_name"] == "entity_ids"

    def test_existing_collection_is_untouched(self):
        store, client = make_store()
        client.collection_exists.return_value = True
        store.ensure_collection(vector_size=384)
        client.create_collection.assert_not_called()


class TestUpsert:
    def test_points_carry_named_vectors_and_full_payload(self):
        store, client = make_store()
        chunk, vector = make_chunk(), make_vector()
        store.upsert_chunks([chunk], [vector])
        points = client.upsert.call_args.kwargs["points"]
        assert points[0].id == chunk.id
        assert points[0].vector["dense"] == [0.1, 0.2, 0.3]
        assert points[0].vector["sparse"].indices == [1, 2]
        assert points[0].payload["text"] == chunk.text
        assert points[0].payload["entity_ids"] == ["component:session-cache"]

    def test_length_mismatch_raises(self):
        store, _ = make_store()
        with pytest.raises(ValueError, match="mismatch"):
            store.upsert_chunks([make_chunk()], [])


class TestDeleteBySource:
    def test_filter_targets_source_uri(self):
        store, client = make_store()
        store.delete_by_source("corpus/adr-001.md")
        selector = client.delete.call_args.kwargs["points_selector"]
        condition = selector.filter.must[0]
        assert condition.key == "source_uri"
        assert condition.match.value == "corpus/adr-001.md"


class TestQuery:
    def test_rrf_fusion_query_with_entity_filter(self):
        store, client = make_store()
        client.query_points.return_value = Mock(
            points=[Mock(payload=make_chunk().model_dump(), score=0.9)]
        )
        hits = store.query(
            dense=[0.1, 0.2, 0.3],
            sparse_indices=[1],
            sparse_values=[1.0],
            limit=5,
            entity_ids=["component:session-cache"],
        )
        kwargs = client.query_points.call_args.kwargs
        assert len(kwargs["prefetch"]) == 2
        assert kwargs["query_filter"] is not None
        assert kwargs["limit"] == 5
        assert hits[0].score == 0.9
        assert hits[0].chunk.text == "The session cache moved to Redis."

    def test_no_entity_filter_when_none_given(self):
        store, client = make_store()
        client.query_points.return_value = Mock(points=[])
        store.query(dense=[0.1], sparse_indices=[1], sparse_values=[1.0], limit=5)
        assert client.query_points.call_args.kwargs["query_filter"] is None


class TestGetByIds:
    def test_empty_ids_short_circuits_without_calling_qdrant(self):
        store, client = make_store()
        assert store.get_by_ids([]) == []
        client.retrieve.assert_not_called()

    def test_retrieves_chunks_with_payload(self):
        store, client = make_store()
        chunk = make_chunk()
        client.retrieve.return_value = [Mock(payload=chunk.model_dump())]
        hits = store.get_by_ids([chunk.id])
        client.retrieve.assert_called_once_with(
            collection_name="test_collection",
            ids=[chunk.id],
            with_payload=True,
        )
        assert len(hits) == 1
        assert hits[0].chunk.id == chunk.id
        assert hits[0].score == 0.0


class TestDropCollection:
    def test_deletes_the_configured_collection(self):
        store, client = make_store()
        store.drop_collection()
        client.delete_collection.assert_called_once_with("test_collection")
