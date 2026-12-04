"""The ontology: fixed vocabulary, validated triples, alias resolution."""

from ontology.ontology.aliases import ALIASES, resolve
from ontology.ontology.entities import Entity, slugify
from ontology.ontology.triples import ALLOWED_TRIPLES, Provenance, Triple
from ontology.ontology.types import EntityType, Predicate

__all__ = [
    "ALIASES",
    "ALLOWED_TRIPLES",
    "Entity",
    "EntityType",
    "Predicate",
    "Provenance",
    "Triple",
    "resolve",
    "slugify",
]
