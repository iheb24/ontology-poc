"""Unit tests for entity linking."""

from ontology.retrieval.linker import build_alias_table, link_entities


def test_alias_mentions_link_to_canonical_ids():
    assert link_entities("which incident was caused by the cache decision?") == ["decision:adr-001"]


def test_longest_surface_form_wins():
    assert link_entities("what changed in the session cache?") == ["component:session-cache"]


def test_word_boundaries_prevent_partial_matches():
    assert link_entities("who cached the response?") == []


def test_canonical_id_passthrough():
    assert link_entities("tell me about service:checkout") == ["service:checkout"]


def test_canonical_id_with_unknown_type_is_ignored():
    assert link_entities("what is widget:thing?") == []


def test_multiple_mentions_link_in_longest_first_order():
    assert link_entities("does the api gateway depend on checkout?") == [
        "service:api-gateway",
        "service:checkout",
    ]


def test_longer_alias_claims_its_span():
    assert link_entities("is sessions redis replicated?") == ["datastore:sessions-redis"]


def test_nothing_links_returns_empty():
    assert link_entities("what is the airspeed velocity of an unladen swallow?") == []


def test_build_alias_table_adds_graph_entities_and_preserves_static_precedence():
    table = build_alias_table(
        graph_entities=[
            ("service:billing-api", "Billing API"),
            ("service:too-short", "ab"),
            ("service:wrong-cache", "Cache"),
        ],
        base={"cache": "component:session-cache"},
    )
    assert link_entities("who owns Billing API?", aliases=table) == ["service:billing-api"]
    assert table["cache"] == "component:session-cache"
    assert "ab" not in table
