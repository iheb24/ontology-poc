"""Qdrant vector adapter.

One collection with named vectors — `dense` (cosine) + `sparse` (client-side
BM25) — fused server-side with RRF. A keyword payload index on `entity_ids`
enables graph-filtered retrieval. The full chunk lives in the payload, so
retrieval never needs a separate document store.
"""

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    Fusion,
    FusionQuery,
    MatchAny,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    Prefetch,
    SparseIndexParams,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from ontology.adapters.embeddings import DenseSparse
from ontology.config import Settings
from ontology.models import Chunk, ScoredPassage

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"


class QdrantVectorStore:
    """Vector store backed by Qdrant hybrid (dense + sparse, RRF fusion)."""

    def __init__(self, settings: Settings, client: QdrantClient | None = None) -> None:
        self._collection = settings.qdrant_collection
        self._client = client or QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key or None,
        )

    def ensure_collection(self, vector_size: int) -> None:
        """Create the collection (idempotent) and the entity_ids keyword index."""
        if self._client.collection_exists(self._collection):
            return
        self._client.create_collection(
            collection_name=self._collection,
            vectors_config={
                DENSE_VECTOR_NAME: VectorParams(size=vector_size, distance=Distance.COSINE),
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: SparseVectorParams(index=SparseIndexParams(on_disk=False)),
            },
        )
        self._client.create_payload_index(
            collection_name=self._collection,
            field_name="entity_ids",
            field_schema=PayloadSchemaType.KEYWORD,
        )

    def drop_collection(self) -> None:
        self._client.delete_collection(self._collection)

    def ping(self) -> bool:
        """Readiness probe: the server answers, regardless of collection state."""
        return bool(self._client.get_collections())

    def upsert_chunks(self, chunks: list[Chunk], vectors: list[DenseSparse]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"chunks/vectors length mismatch: {len(chunks)} != {len(vectors)}")
        points = [
            PointStruct(
                id=chunk.id,
                vector={
                    DENSE_VECTOR_NAME: vector.dense,
                    SPARSE_VECTOR_NAME: SparseVector(
                        indices=vector.sparse_indices,
                        values=vector.sparse_values,
                    ),
                },
                payload=chunk.model_dump(),
            )
            for chunk, vector in zip(chunks, vectors)
        ]
        self._client.upsert(collection_name=self._collection, points=points)

    def delete_by_source(self, source_uri: str) -> None:
        """Delete every chunk a document produced (called before re-ingestion)."""
        self._client.delete(
            collection_name=self._collection,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[
                        FieldCondition(
                            key="source_uri",
                            match=MatchValue(value=source_uri),
                        )
                    ]
                )
            ),
        )

    def query(
        self,
        *,
        dense: list[float],
        sparse_indices: list[int],
        sparse_values: list[float],
        limit: int,
        entity_ids: list[str] | None = None,
    ) -> list[ScoredPassage]:
        """Hybrid RRF query, optionally restricted to chunks mentioning the
        graph-connected entities."""
        query_filter = None
        if entity_ids:
            query_filter = Filter(
                must=[FieldCondition(key="entity_ids", match=MatchAny(any=entity_ids))]
            )
        response = self._client.query_points(
            collection_name=self._collection,
            prefetch=[
                Prefetch(query=dense, using=DENSE_VECTOR_NAME, limit=limit),
                Prefetch(
                    query=SparseVector(indices=sparse_indices, values=sparse_values),
                    using=SPARSE_VECTOR_NAME,
                    limit=limit,
                ),
            ],
            query=FusionQuery(fusion=Fusion.RRF),
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )
        return [
            ScoredPassage(chunk=Chunk(**point.payload), score=point.score)
            for point in response.points
        ]

    def get_by_ids(self, chunk_ids: list[str]) -> list[ScoredPassage]:
        """Fetch provenance chunks directly by ID so graph edges can surface
        second-hop evidence even when query similarity alone misses it."""
        if not chunk_ids:
            return []
        points = self._client.retrieve(
            collection_name=self._collection,
            ids=chunk_ids,
            with_payload=True,
        )
        return [
            ScoredPassage(chunk=Chunk(**point.payload), score=0.0)
            for point in points
            if point.payload
        ]
