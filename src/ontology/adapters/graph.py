"""FalkorDB graph adapter.

Nodes are canonical entities (`type:slug`); edges are validated triples
carrying `chunk_id` + `source_uri` provenance. All values are parameterized;
only enum-validated labels and relationship types are interpolated into the
Cypher strings.
"""

from pydantic import BaseModel

from ontology.config import Settings
from ontology.ontology import Entity, Triple


class GraphPath(BaseModel):
    """One traversal result: the entity chain, its relations, and provenance.

    Paths are walked undirected, so `directions[i]` records whether the i-th
    relation actually runs from entities[i] to entities[i+1] (True) or points
    backwards (False) — the serializer must not invent direction.
    """

    entities: list[str]
    predicates: list[str]
    chunk_ids: list[str]
    source_uris: list[str]
    directions: list[bool] = []


class GraphStats(BaseModel):
    node_count: int
    edge_count: int
    nodes_by_type: dict[str, int]


class FalkorGraphStore:
    """Graph store backed by FalkorDB (Redis-protocol Cypher)."""

    def __init__(self, settings: Settings, graph=None) -> None:
        if graph is None:
            from falkordb import FalkorDB

            db = FalkorDB(
                host=settings.falkordb_host,
                port=settings.falkordb_port,
                password=settings.falkordb_password or None,
            )
            graph = db.select_graph(settings.falkordb_graph_name)
        self._graph = graph

    def upsert_entity(self, entity: Entity) -> None:
        label = entity.type.value  # enum-validated, safe to interpolate
        self._graph.query(
            f"MERGE (n:{label} {{id: $id}}) SET n.name = $name, n.type = $type",
            {"id": entity.id, "name": entity.name, "type": entity.type.value},
        )

    def upsert_triple(self, triple: Triple) -> None:
        self.upsert_entity(triple.subject)
        self.upsert_entity(triple.object)
        rel = triple.predicate.value  # enum-validated, safe to interpolate
        self._graph.query(
            "MATCH (s {id: $sid}), (o {id: $oid}) "
            f"MERGE (s)-[r:{rel} {{chunk_id: $chunk_id}}]->(o) "
            "SET r.source_uri = $source_uri",
            {
                "sid": triple.subject.id,
                "oid": triple.object.id,
                "chunk_id": triple.provenance.chunk_id,
                "source_uri": triple.provenance.source_uri,
            },
        )

    def delete_document_edges(self, source_uri: str) -> int:
        """Delete every edge a document produced; returns the count.

        Called before re-ingesting a changed document so updated documents
        never leave stale edges behind. Orphan nodes are harmless: traversal
        only follows edges.
        """
        result = self._graph.query(
            "MATCH ()-[r {source_uri: $source_uri}]->() DELETE r",
            {"source_uri": source_uri},
        )
        return result.relationships_deleted

    def traverse(self, entity_ids: list[str], max_hops: int = 2) -> list[GraphPath]:
        """Walk 1–3 hops from the given entities, in both directions.

        Hop counts cannot be Cypher parameters, so the value is clamped to
        1..3 and interpolated as an int; everything else is parameterized.
        Each path also reports per-edge direction via startNode comparison.
        """
        hops = min(max(int(max_hops), 1), 3)
        result = self._graph.query(
            f"MATCH path = (start)-[*1..{hops}]-(other) "
            "WHERE start.id IN $ids "
            "RETURN [n IN nodes(path) | n.id] AS entities, "
            "[r IN relationships(path) | type(r)] AS predicates, "
            "[r IN relationships(path) | r.chunk_id] AS chunk_ids, "
            "[r IN relationships(path) | r.source_uri] AS source_uris, "
            "[i IN range(0, size(relationships(path)) - 1) | "
            "startNode(relationships(path)[i]) = nodes(path)[i]] AS directions",
            {"ids": entity_ids},
        )
        return [
            GraphPath(
                entities=row[0],
                predicates=row[1],
                chunk_ids=row[2],
                source_uris=row[3],
                directions=row[4],
            )
            for row in result.result_set
        ]

    def list_entities(self) -> list[tuple[str, str]]:
        """Return all (id, name) pairs in the graph for dynamic entity linking."""
        rows = self._graph.query("MATCH (n) RETURN n.id, n.name").result_set
        return [(row[0], row[1]) for row in rows if row[0] and row[1]]

    def stats(self) -> GraphStats:
        node_count = self._graph.query("MATCH (n) RETURN count(n)").result_set[0][0]
        edge_count = self._graph.query("MATCH ()-[r]->() RETURN count(r)").result_set[0][0]
        rows = self._graph.query("MATCH (n) RETURN n.type, count(n)").result_set
        return GraphStats(
            node_count=node_count,
            edge_count=edge_count,
            nodes_by_type={row[0]: row[1] for row in rows},
        )
