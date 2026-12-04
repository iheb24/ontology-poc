"""The fixed vocabulary of the graph: entity types and predicates.

This is a typed shopping list, not the Semantic Web — no OWL/RDF/SPARQL.
The LLM may propose anything; this module is what disposes.
"""

from enum import StrEnum


class EntityType(StrEnum):
    SERVICE = "service"
    COMPONENT = "component"
    DATASTORE = "datastore"
    TEAM = "team"
    INCIDENT = "incident"
    DECISION = "decision"


class Predicate(StrEnum):
    DEPENDS_ON = "depends_on"
    OWNS = "owns"
    READS_FROM = "reads_from"
    WRITES_TO = "writes_to"
    CAUSED_BY = "caused_by"
    MITIGATED_BY = "mitigated_by"
    SUPERSEDES = "supersedes"
    AFFECTS = "affects"
