"""Unit tests for the ontology: validation rules, canonical IDs, aliases."""

import pytest
from pydantic import ValidationError

from ontology.ontology import (
    ALIASES,
    ALLOWED_TRIPLES,
    Entity,
    EntityType,
    Predicate,
    Provenance,
    Triple,
    resolve,
    slugify,
)

PROV = Provenance(chunk_id="00000000-0000-5000-8000-000000000000", source_uri="corpus/adr-001.md")


def entity(type_: EntityType, name: str, slug: str | None = None) -> Entity:
    return Entity(type=type_, name=name, slug=slug)


class TestAllowedTriples:
    def test_valid_triple_is_accepted(self):
        triple = Triple(
            subject=entity(EntityType.TEAM, "Payments"),
            predicate=Predicate.OWNS,
            object=entity(EntityType.SERVICE, "Checkout"),
            provenance=PROV,
        )
        assert triple.subject.type is EntityType.TEAM

    @pytest.mark.parametrize(
        ("subject_type", "predicate", "object_type"),
        [
            (EntityType.TEAM, Predicate.CAUSED_BY, EntityType.INCIDENT),
            (EntityType.SERVICE, Predicate.OWNS, EntityType.TEAM),
            (EntityType.DECISION, Predicate.SUPERSEDES, EntityType.SERVICE),
            (EntityType.DATASTORE, Predicate.READS_FROM, EntityType.SERVICE),
        ],
    )
    def test_invalid_triples_raise(self, subject_type, predicate, object_type):
        with pytest.raises(ValidationError, match="not allowed by ontology"):
            Triple(
                subject=entity(subject_type, "a"),
                predicate=predicate,
                object=entity(object_type, "b"),
                provenance=PROV,
            )

    def test_every_predicate_is_usable(self):
        used = {predicate for _, predicate, _ in ALLOWED_TRIPLES}
        assert used == set(Predicate)

    def test_provenance_is_required(self):
        with pytest.raises(ValidationError):
            Triple(
                subject=entity(EntityType.TEAM, "Payments"),
                predicate=Predicate.OWNS,
                object=entity(EntityType.SERVICE, "Checkout"),
            )


class TestCanonicalIds:
    def test_id_is_type_colon_slug(self):
        assert entity(EntityType.SERVICE, "Checkout Service").id == "service:checkout-service"

    def test_explicit_slug_wins(self):
        entity_ = entity(EntityType.SERVICE, "The Checkout Service", slug="checkout")
        assert entity_.id == "service:checkout"

    def test_ids_are_stable_across_runs(self):
        first = entity(EntityType.DECISION, "ADR 001: Session Cache")
        second = entity(EntityType.DECISION, "ADR 001: Session Cache")
        assert first.id == second.id == "decision:adr-001-session-cache"

    def test_invalid_slug_is_rejected(self):
        with pytest.raises(ValidationError):
            entity(EntityType.SERVICE, "Checkout", slug="Not A Slug!")

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("Checkout Service", "checkout-service"),
            ("  Spaces  Everywhere  ", "spaces-everywhere"),
            ("Sessions: Cache!", "sessions-cache"),
            ("Already-Slugged", "already-slugged"),
        ],
    )
    def test_slugify(self, raw, expected):
        assert slugify(raw) == expected


class TestAliases:
    def test_alias_resolves_to_canonical_id(self):
        assert resolve("checkout service") == ["service:checkout"]

    def test_resolution_is_case_and_whitespace_insensitive(self):
        assert resolve("  Checkout   Service ") == ["service:checkout"]

    def test_canonical_id_passthrough(self):
        assert resolve("service:checkout") == ["service:checkout"]

    def test_canonical_id_with_unknown_type_returns_empty(self):
        assert resolve("widget:checkout") == []

    def test_unknown_surface_form_returns_empty(self):
        assert resolve("some random words") == []

    def test_alias_targets_cover_every_entity_type(self):
        covered = {canonical.split(":", 1)[0] for canonical in ALIASES.values()}
        assert covered == {entity_type.value for entity_type in EntityType}

    def test_alias_targets_are_wellformed_ids(self):
        for canonical in ALIASES.values():
            assert resolve(canonical) == [canonical]
