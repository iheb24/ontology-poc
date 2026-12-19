from ontology.ontology.triples import ALLOWED_TRIPLES
from ontology.ontology.types import Predicate
from ontology.sdk_comparison.schema import (
    ENTITY_LABELS,
    build_sdk_ontology,
    build_sdk_ontology_v2,
    build_sdk_ontology_v3,
    sdk_ontology_version,
)


def test_translation_contains_exact_original_vocabulary_and_patterns():
    ontology = build_sdk_ontology()
    assert len(ontology.entities) == 6
    assert len(ontology.relations) == 8
    assert sum(len(relation.patterns) for relation in ontology.relations) == 22
    assert {entity.label for entity in ontology.entities} == set(ENTITY_LABELS.values())
    assert all(not entity.properties for entity in ontology.entities)

    actual = {
        (source, relation.label, target)
        for relation in ontology.relations
        for source, target in relation.patterns
    }
    expected = {
        (ENTITY_LABELS[subject], predicate.value.upper(), ENTITY_LABELS[object_])
        for subject, predicate, object_ in ALLOWED_TRIPLES
    }
    assert actual == expected


def test_every_original_predicate_has_a_translation():
    ontology = build_sdk_ontology()
    assert {relation.label for relation in ontology.relations} == {
        predicate.value.upper() for predicate in Predicate
    }
    assert all(relation.patterns for relation in ontology.relations)


def test_v2_changes_guidance_only_not_the_ontology_contract():
    v1 = build_sdk_ontology()
    v2 = build_sdk_ontology_v2()
    assert [(entity.label, entity.properties) for entity in v2.entities] == [
        (entity.label, entity.properties) for entity in v1.entities
    ]
    assert [(relation.label, relation.patterns) for relation in v2.relations] == [
        (relation.label, relation.patterns) for relation in v1.relations
    ]
    assert any(
        "Never Team -> Decision" in (relation.description or "") for relation in v2.relations
    )
    assert any("explicit identifier" in (entity.description or "") for entity in v2.entities)
    assert sdk_ontology_version("v1").model_dump() == v1.model_dump()
    assert sdk_ontology_version("v2").model_dump() == v2.model_dump()


def test_v3_adds_typed_attributes_and_table_mappings():
    v3 = build_sdk_ontology_v3()
    assert sdk_ontology_version("v3").model_dump() == v3.model_dump()
    by_label = {entity.label: entity for entity in v3.entities}
    assert {prop.name for prop in by_label["Service"].properties} == {"tier", "slo_p99_ms"}
    assert {prop.name for prop in by_label["Incident"].properties} == {
        "severity",
        "duration_minutes",
        "incident_date",
    }
    assert {mapping.source for mapping in v3.tables} == {
        "service_catalog.csv",
        "datastore_inventory.csv",
    }
    no_slo = build_sdk_ontology_v3(include_tables=False, include_service_slo=False)
    assert not no_slo.tables
    no_slo_service = next(e for e in no_slo.entities if e.label == "Service")
    assert [prop.name for prop in no_slo_service.properties] == ["tier"]
