"""Triples: validated (subject, predicate, object) edges with provenance.

Every edge in the graph carries the exact chunk and document it came from —
that is what later turns a graph path into a verifiable citation.
"""

from pydantic import BaseModel, model_validator

from ontology.exceptions import OntologyViolation
from ontology.ontology.entities import Entity
from ontology.ontology.types import EntityType, Predicate

#: The whitelist of (subject_type, predicate, object_type) combinations the
#: graph accepts. Anything else is rejected before it reaches the database.
ALLOWED_TRIPLES: frozenset[tuple[EntityType, Predicate, EntityType]] = frozenset(
    {
        (EntityType.SERVICE, Predicate.DEPENDS_ON, EntityType.SERVICE),
        (EntityType.SERVICE, Predicate.DEPENDS_ON, EntityType.COMPONENT),
        (EntityType.SERVICE, Predicate.DEPENDS_ON, EntityType.DATASTORE),
        (EntityType.COMPONENT, Predicate.DEPENDS_ON, EntityType.COMPONENT),
        (EntityType.COMPONENT, Predicate.DEPENDS_ON, EntityType.DATASTORE),
        (EntityType.TEAM, Predicate.OWNS, EntityType.SERVICE),
        (EntityType.TEAM, Predicate.OWNS, EntityType.COMPONENT),
        (EntityType.TEAM, Predicate.OWNS, EntityType.DATASTORE),
        (EntityType.SERVICE, Predicate.READS_FROM, EntityType.DATASTORE),
        (EntityType.COMPONENT, Predicate.READS_FROM, EntityType.DATASTORE),
        (EntityType.SERVICE, Predicate.WRITES_TO, EntityType.DATASTORE),
        (EntityType.COMPONENT, Predicate.WRITES_TO, EntityType.DATASTORE),
        (EntityType.INCIDENT, Predicate.CAUSED_BY, EntityType.DECISION),
        (EntityType.INCIDENT, Predicate.CAUSED_BY, EntityType.COMPONENT),
        (EntityType.INCIDENT, Predicate.MITIGATED_BY, EntityType.DECISION),
        (EntityType.DECISION, Predicate.SUPERSEDES, EntityType.DECISION),
        (EntityType.DECISION, Predicate.AFFECTS, EntityType.SERVICE),
        (EntityType.DECISION, Predicate.AFFECTS, EntityType.COMPONENT),
        (EntityType.DECISION, Predicate.AFFECTS, EntityType.DATASTORE),
        (EntityType.INCIDENT, Predicate.AFFECTS, EntityType.SERVICE),
        (EntityType.INCIDENT, Predicate.AFFECTS, EntityType.COMPONENT),
        (EntityType.INCIDENT, Predicate.AFFECTS, EntityType.DATASTORE),
    }
)


class Provenance(BaseModel):
    """Where a fact came from: the exact chunk and its document."""

    chunk_id: str
    source_uri: str


class Triple(BaseModel):
    """One edge. The whitelist is enforced on every construction — the LLM
    proposes, the ontology disposes."""

    subject: Entity
    predicate: Predicate
    object: Entity
    provenance: Provenance

    @model_validator(mode="after")
    def _check_allowed(self) -> "Triple":
        key = (self.subject.type, self.predicate, self.object.type)
        if key not in ALLOWED_TRIPLES:
            raise OntologyViolation(
                f"triple not allowed by ontology: {key[0]} --{key[1]}--> {key[2]}"
            )
        return self
