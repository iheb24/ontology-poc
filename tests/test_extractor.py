"""Unit tests for the extraction loop: name resolution + ontology validation."""

from unittest.mock import Mock

from ontology.ingest.chunker import chunk_markdown
from ontology.ingest.extractor import (
    ExtractedEntity,
    ExtractedTriple,
    ExtractionResult,
    FactExtractor,
    resolve_extraction,
)
from ontology.ontology import EntityType, Predicate

CHUNK = chunk_markdown("# Doc\n\nbody\n", "corpus/doc.md")[0]


def make_result() -> ExtractionResult:
    return ExtractionResult(
        entities=[
            ExtractedEntity(type=EntityType.TEAM, name="Payments"),
            ExtractedEntity(type=EntityType.SERVICE, name="Checkout"),
        ],
        triples=[ExtractedTriple(subject="Payments", predicate=Predicate.OWNS, object="Checkout")],
    )


class TestResolveExtraction:
    def test_names_resolve_to_canonical_entities(self):
        outcome = resolve_extraction(make_result(), CHUNK)
        assert outcome.rejected == 0
        triple = outcome.triples[0]
        assert triple.subject.id == "team:payments"
        assert triple.object.id == "service:checkout"
        assert triple.provenance.chunk_id == CHUNK.id
        assert triple.provenance.source_uri == "corpus/doc.md"

    def test_entity_ids_are_unique_and_sorted(self):
        outcome = resolve_extraction(make_result(), CHUNK)
        assert outcome.entity_ids == ["service:checkout", "team:payments"]

    def test_canonical_id_references_resolve(self):
        result = make_result()
        result.triples[0].subject = "team:payments"
        outcome = resolve_extraction(result, CHUNK)
        assert outcome.rejected == 0
        assert outcome.triples[0].subject.id == "team:payments"

    def test_unknown_endpoint_is_rejected(self):
        result = make_result()
        result.triples[0].object = "Ghost"
        outcome = resolve_extraction(result, CHUNK)
        assert outcome.triples == []
        assert outcome.rejected == 1

    def test_surface_alias_canonicalizes_entity_slug(self):
        result = ExtractionResult(
            entities=[
                ExtractedEntity(type=EntityType.TEAM, name="Payments team"),
                ExtractedEntity(type=EntityType.SERVICE, name="Checkout service"),
            ],
            triples=[
                ExtractedTriple(
                    subject="Payments team",
                    predicate=Predicate.OWNS,
                    object="Checkout service",
                )
            ],
        )
        outcome = resolve_extraction(result, CHUNK)
        assert outcome.rejected == 0
        assert outcome.entity_ids == ["service:checkout", "team:payments"]
        assert outcome.triples[0].subject.id == "team:payments"
        assert outcome.triples[0].object.id == "service:checkout"

    def test_triple_reference_resolves_via_alias_against_chunk_entity(self):
        result = ExtractionResult(
            entities=[
                ExtractedEntity(type=EntityType.TEAM, name="Payments"),
                ExtractedEntity(type=EntityType.SERVICE, name="Checkout"),
            ],
            triples=[
                ExtractedTriple(
                    subject="Payments team",
                    predicate=Predicate.OWNS,
                    object="Checkout service",
                )
            ],
        )
        outcome = resolve_extraction(result, CHUNK)
        assert outcome.rejected == 0
        assert outcome.triples[0].subject.id == "team:payments"
        assert outcome.triples[0].object.id == "service:checkout"

    def test_curated_alias_canonicalizes_mislabeled_entity_type(self):
        result = ExtractionResult(
            entities=[ExtractedEntity(type=EntityType.SERVICE, name="Pricing Engine")],
            triples=[],
        )
        outcome = resolve_extraction(result, CHUNK)
        assert outcome.entity_ids == ["component:pricing-engine"]

    def test_ontology_violation_is_rejected(self):
        result = ExtractionResult(
            entities=[
                ExtractedEntity(type=EntityType.TEAM, name="Payments"),
                ExtractedEntity(type=EntityType.INCIDENT, name="INC-001"),
            ],
            triples=[
                ExtractedTriple(subject="Payments", predicate=Predicate.CAUSED_BY, object="INC-001")
            ],
        )
        outcome = resolve_extraction(result, CHUNK)
        assert outcome.triples == []
        assert outcome.rejected == 1


class TestFactExtractor:
    def test_llm_output_is_resolved_against_the_chunk(self):
        llm = Mock()
        llm.extract.return_value = make_result()
        outcome = FactExtractor(llm).extract_chunk(CHUNK)
        assert outcome.triples[0].predicate is Predicate.OWNS
        kwargs = llm.extract.call_args.kwargs
        assert kwargs["response_model"] is ExtractionResult
        assert "corpus/doc.md > Doc" in kwargs["prompt"]
