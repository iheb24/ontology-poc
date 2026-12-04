"""Smoke check: round-trip one triple and one chunk against real FalkorDB
and Qdrant containers.

    docker run -d --name ontology-falkordb -p 6379:6379 -p 3000:3000 falkordb/falkordb
    docker run -d --name ontology-qdrant -p 6333:6333 qdrant/qdrant
    uv run python scripts/smoke_stores.py

Uses a dedicated `*_smoke` graph and collection, and deletes both at the
end — the configured production names are never touched.
"""

import sys
import uuid

from ontology.adapters.embeddings import DenseSparse
from ontology.adapters.graph import FalkorGraphStore
from ontology.adapters.vector import QdrantVectorStore
from ontology.config import Settings, get_settings
from ontology.models import Chunk
from ontology.ontology import Entity, EntityType, Predicate, Provenance, Triple

SMOKE_SOURCE = "smoke"
SMOKE_CHUNK_ID = str(uuid.uuid5(uuid.NAMESPACE_URL, "smoke#0"))


def check_graph(settings: Settings) -> None:
    from falkordb import FalkorDB

    db = FalkorDB(
        host=settings.falkordb_host,
        port=settings.falkordb_port,
        password=settings.falkordb_password or None,
    )
    smoke_graph = db.select_graph(f"{settings.falkordb_graph_name}_smoke")
    store = FalkorGraphStore(settings, graph=smoke_graph)
    triple = Triple(
        subject=Entity(type=EntityType.TEAM, name="Smoke Team", slug="smoke-team"),
        predicate=Predicate.OWNS,
        object=Entity(type=EntityType.SERVICE, name="Smoke Service", slug="smoke-service"),
        provenance=Provenance(chunk_id=SMOKE_CHUNK_ID, source_uri=SMOKE_SOURCE),
    )
    store.upsert_triple(triple)
    paths = store.traverse(["team:smoke-team"], max_hops=1)
    assert any("service:smoke-service" in path.entities for path in paths), "triple not found"
    deleted = store.delete_document_edges(SMOKE_SOURCE)
    assert deleted == 1, f"expected 1 deleted edge, got {deleted}"
    smoke_graph.delete()
    print("graph: triple round-trip OK, smoke graph deleted")


def check_vector(settings: Settings) -> None:
    from qdrant_client import QdrantClient

    client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None)
    collection = f"{settings.qdrant_collection}_smoke"
    store = QdrantVectorStore(
        settings.model_copy(update={"qdrant_collection": collection}),
        client=client,
    )
    store.ensure_collection(vector_size=8)
    chunk = Chunk(
        id=SMOKE_CHUNK_ID,
        source_uri=SMOKE_SOURCE,
        index=0,
        heading_path="",
        text="smoke chunk about the checkout service",
        entity_ids=["service:smoke-service"],
    )
    vector = DenseSparse(dense=[0.1] * 8, sparse_indices=[1, 2], sparse_values=[0.5, 0.5])
    store.upsert_chunks([chunk], [vector])
    hits = store.query(
        dense=vector.dense,
        sparse_indices=vector.sparse_indices,
        sparse_values=vector.sparse_values,
        limit=5,
        entity_ids=["service:smoke-service"],
    )
    assert hits and hits[0].chunk.text == chunk.text, f"chunk not found: {hits}"
    store.delete_by_source(SMOKE_SOURCE)
    store.drop_collection()
    print("vector: chunk round-trip OK, smoke collection dropped")


def main() -> int:
    settings = get_settings()
    check_graph(settings)
    check_vector(settings)
    print("smoke: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
