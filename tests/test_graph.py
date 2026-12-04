"""Unit tests for the FalkorDB graph adapter (mocked graph handle)."""

from unittest.mock import Mock

from ontology.adapters.graph import FalkorGraphStore, GraphPath, GraphStats
from ontology.config import Settings
from ontology.ontology import Entity, EntityType, Predicate, Provenance, Triple

PROV = Provenance(chunk_id="chunk-1", source_uri="corpus/adr-001.md")


def make_store():
    graph = Mock()
    settings = Settings(_env_file=None, falkordb_graph_name="test_graph")
    return FalkorGraphStore(settings, graph=graph), graph


def make_triple() -> Triple:
    return Triple(
        subject=Entity(type=EntityType.TEAM, name="Payments", slug="payments"),
        predicate=Predicate.OWNS,
        object=Entity(type=EntityType.SERVICE, name="Checkout", slug="checkout"),
        provenance=PROV,
    )


class TestUpsert:
    def test_entity_uses_parameterized_merge_with_type_label(self):
        store, graph = make_store()
        store.upsert_entity(Entity(type=EntityType.SERVICE, name="Checkout", slug="checkout"))
        query, params = graph.query.call_args.args
        assert "MERGE (n:service" in query
        assert params == {"id": "service:checkout", "name": "Checkout", "type": "service"}

    def test_triple_creates_nodes_then_edge_with_provenance(self):
        store, graph = make_store()
        store.upsert_triple(make_triple())
        assert graph.query.call_count == 3
        edge_query, edge_params = graph.query.call_args_list[2].args
        assert "MERGE (s)-[r:owns" in edge_query
        assert "$sid" in edge_query and "$oid" in edge_query
        assert edge_params == {
            "sid": "team:payments",
            "oid": "service:checkout",
            "chunk_id": "chunk-1",
            "source_uri": "corpus/adr-001.md",
        }


class TestDeleteDocumentEdges:
    def test_deletes_by_source_uri_and_returns_count(self):
        store, graph = make_store()
        graph.query.return_value = Mock(relationships_deleted=5)
        assert store.delete_document_edges("corpus/adr-001.md") == 5
        query, params = graph.query.call_args.args
        assert "source_uri: $source_uri" in query
        assert params == {"source_uri": "corpus/adr-001.md"}


class TestTraverse:
    def test_hops_are_clamped_to_three(self):
        store, graph = make_store()
        graph.query.return_value = Mock(result_set=[])
        store.traverse(["team:payments"], max_hops=7)
        assert "*1..3" in graph.query.call_args.args[0]

    def test_hops_floor_is_one(self):
        store, graph = make_store()
        graph.query.return_value = Mock(result_set=[])
        store.traverse(["team:payments"], max_hops=0)
        assert "*1..1" in graph.query.call_args.args[0]

    def test_paths_are_parsed(self):
        store, graph = make_store()
        graph.query.return_value = Mock(
            result_set=[
                [
                    ["team:payments", "service:checkout"],
                    ["owns"],
                    ["chunk-1"],
                    ["corpus/adr-001.md"],
                    [True],
                ]
            ]
        )
        assert store.traverse(["team:payments"]) == [
            GraphPath(
                entities=["team:payments", "service:checkout"],
                predicates=["owns"],
                chunk_ids=["chunk-1"],
                source_uris=["corpus/adr-001.md"],
                directions=[True],
            )
        ]


class TestListEntities:
    def test_returns_id_name_pairs_and_skips_incomplete_rows(self):
        store, graph = make_store()
        graph.query.return_value = Mock(
            result_set=[
                ["service:checkout", "Checkout"],
                ["team:payments", "Payments"],
                [None, "Orphan"],
                ["service:unnamed", None],
            ]
        )
        assert store.list_entities() == [
            ("service:checkout", "Checkout"),
            ("team:payments", "Payments"),
        ]


class TestStats:
    def test_counts_and_type_breakdown(self):
        store, graph = make_store()
        graph.query.side_effect = [
            Mock(result_set=[[7]]),
            Mock(result_set=[[12]]),
            Mock(result_set=[["service", 3], ["team", 4]]),
        ]
        assert store.stats() == GraphStats(
            node_count=7,
            edge_count=12,
            nodes_by_type={"service": 3, "team": 4},
        )
