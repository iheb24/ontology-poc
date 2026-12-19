"""One-way translation of the original whitelist into a GraphRAG SDK ontology."""

from graphrag_sdk import Attribute, Column, Entity, Ontology, Relation, TableMapping

from ontology.ontology.triples import ALLOWED_TRIPLES
from ontology.ontology.types import EntityType, Predicate

ENTITY_LABELS = {
    EntityType.SERVICE: "Service",
    EntityType.COMPONENT: "Component",
    EntityType.DATASTORE: "Datastore",
    EntityType.TEAM: "Team",
    EntityType.INCIDENT: "Incident",
    EntityType.DECISION: "Decision",
}

ENTITY_DESCRIPTIONS = {
    EntityType.SERVICE: "A user-facing or internal engineering service.",
    EntityType.COMPONENT: "A named component used by one or more services.",
    EntityType.DATASTORE: "A database, cache, stream, or other data store.",
    EntityType.TEAM: "An engineering team that owns a service, component, or datastore.",
    EntityType.INCIDENT: "A specifically identified operational incident.",
    EntityType.DECISION: "A specifically identified architecture decision record.",
}

RELATION_DESCRIPTIONS = {
    Predicate.DEPENDS_ON: "The source service or component depends on the target.",
    Predicate.OWNS: "The team owns the service, component, or datastore.",
    Predicate.READS_FROM: "The service or component reads from the datastore.",
    Predicate.WRITES_TO: "The service or component writes to the datastore.",
    Predicate.CAUSED_BY: "The incident was caused by the decision or component.",
    Predicate.MITIGATED_BY: "The incident was mitigated by the decision.",
    Predicate.SUPERSEDES: "The decision supersedes the earlier decision.",
    Predicate.AFFECTS: "The decision or incident affects the service, component, or datastore.",
}


def build_sdk_ontology() -> Ontology:
    entities = [
        Entity(
            label=ENTITY_LABELS[entity_type],
            description=ENTITY_DESCRIPTIONS[entity_type],
        )
        for entity_type in EntityType
    ]
    relations = []
    for predicate in Predicate:
        patterns = [
            (ENTITY_LABELS[subject], ENTITY_LABELS[object_])
            for subject, relation_predicate, object_ in sorted(
                ALLOWED_TRIPLES,
                key=lambda item: (
                    list(Predicate).index(item[1]),
                    list(EntityType).index(item[0]),
                    list(EntityType).index(item[2]),
                ),
            )
            if relation_predicate is predicate
        ]
        relations.append(
            Relation(
                label=predicate.value.upper(),
                description=RELATION_DESCRIPTIONS[predicate],
                patterns=patterns,
            )
        )
    return Ontology(entities=entities, relations=relations)


V2_ENTITY_DESCRIPTIONS = {
    EntityType.SERVICE: (
        "A named business service such as Checkout or Search. Use exact canonical names; "
        "never classify components, datastores, incidents, decisions, or generic 'service' "
        "text as services."
    ),
    EntityType.COMPONENT: (
        "A named technical component such as Session Cache, Fraud Scorer, or Search Indexer. "
        "Do not classify a service or datastore as a component unless the text explicitly "
        "identifies it."
    ),
    EntityType.DATASTORE: (
        "A named persistence or streaming system such as Sessions Redis or Events Stream. "
        "Never classify a service or component as a datastore merely because it handles data."
    ),
    EntityType.TEAM: (
        "A named engineering team such as Platform team. Teams own services, components, "
        "and datastores; never turn ADRs, incidents, or services into teams."
    ),
    EntityType.INCIDENT: (
        "An incident with an explicit identifier such as INC-001. Do not use generic failures, "
        "dates, or incident headlines as incident entities."
    ),
    EntityType.DECISION: (
        "An architecture decision with an explicit identifier such as ADR-001. Do not use generic "
        "'decision' text, services, or teams as decision entities."
    ),
}

V2_RELATION_DESCRIPTIONS = {
    Predicate.DEPENDS_ON: (
        "Only Service/Component depends on Service/Component/Datastore. Never reverse a dependency "
        "or turn a datastore into a service."
    ),
    Predicate.OWNS: (
        "Only Team -> Service/Component/Datastore. Never Team -> Decision, Decision -> Team, "
        "or ownership between two services."
    ),
    Predicate.READS_FROM: (
        "Only Service/Component -> Datastore. Never read from another component or service."
    ),
    Predicate.WRITES_TO: (
        "Only Service/Component -> Datastore. Never write to another component or service."
    ),
    Predicate.CAUSED_BY: (
        "Only Incident -> Decision/Component. Never Decision -> Incident or Incident -> Team."
    ),
    Predicate.MITIGATED_BY: (
        "Only Incident -> Decision. Never Decision -> Incident or Incident -> Component."
    ),
    Predicate.SUPERSEDES: (
        "Only Decision -> Decision. Never supersede a service, component, or team."
    ),
    Predicate.AFFECTS: (
        "Only Decision/Incident -> Service/Component/Datastore. Never reverse the relation "
        "or connect teams, datastores, or incidents as affected endpoints."
    ),
}


def build_sdk_ontology_v2() -> Ontology:
    base = build_sdk_ontology()
    reverse_entities = {value: key for key, value in ENTITY_LABELS.items()}
    reverse_relations = {predicate.value.upper(): predicate for predicate in Predicate}
    return Ontology(
        entities=[
            entity.model_copy(
                update={"description": V2_ENTITY_DESCRIPTIONS[reverse_entities[entity.label]]}
            )
            for entity in base.entities
        ],
        relations=[
            relation.model_copy(
                update={"description": V2_RELATION_DESCRIPTIONS[reverse_relations[relation.label]]}
            )
            for relation in base.relations
        ],
    )


V3_ENTITY_ATTRIBUTES = {
    "Service": [
        Attribute(
            name="tier",
            type="STRING",
            description="Service criticality tier such as 'critical' or 'standard'.",
        ),
        Attribute(
            name="slo_p99_ms",
            type="INTEGER",
            description="Documented p99 latency SLO target in milliseconds if stated.",
        ),
    ],
    "Incident": [
        Attribute(
            name="severity",
            type="STRING",
            description="Incident severity identifier such as 'SEV-1', 'SEV-2', or 'SEV-3'.",
        ),
        Attribute(
            name="duration_minutes",
            type="INTEGER",
            description="Total outage or incident duration converted to integer minutes.",
        ),
        Attribute(
            name="incident_date",
            type="DATE",
            description="Incident date in ISO 8601 format (YYYY-MM-DD).",
        ),
    ],
    "Decision": [
        Attribute(
            name="status",
            type="STRING",
            description="Decision status such as 'accepted' or 'superseded'.",
        ),
        Attribute(
            name="decision_date",
            type="DATE",
            description="Decision date in ISO 8601 format (YYYY-MM-DD).",
        ),
    ],
}


def build_continuity_table_mappings() -> list[TableMapping]:
    return [
        TableMapping(
            source="service_catalog.csv",
            label="Service",
            name="service_name",
            properties={
                "tier": Column("tier", "STRING", "Service criticality tier"),
                "monthly_cost_usd": Column(
                    "monthly_cost_usd", "INTEGER", "Monthly cloud spend in USD"
                ),
                "pci_in_scope": Column(
                    "pci_in_scope", "BOOLEAN", "Whether the service is in PCI-DSS scope"
                ),
                "error_budget_remaining_pct": Column(
                    "error_budget_remaining_pct",
                    "INTEGER",
                    "Remaining monthly error budget percentage",
                ),
            },
        ),
        TableMapping(
            source="datastore_inventory.csv",
            label="Datastore",
            name="datastore_name",
            properties={
                "engine": Column("engine", "STRING", "Database or streaming engine"),
                "monthly_cost_usd": Column(
                    "monthly_cost_usd", "INTEGER", "Monthly cloud spend in USD"
                ),
                "multi_az": Column(
                    "multi_az",
                    "BOOLEAN",
                    "Whether deployed across multiple availability zones",
                ),
            },
        ),
    ]


def build_sdk_ontology_v3(
    *,
    include_tables: bool = True,
    include_service_slo: bool = True,
) -> Ontology:
    base = build_sdk_ontology_v2()
    entities = []
    for entity in base.entities:
        attrs = list(V3_ENTITY_ATTRIBUTES.get(entity.label, []))
        if not include_service_slo and entity.label == "Service":
            attrs = [attr for attr in attrs if attr.name != "slo_p99_ms"]
        entities.append(entity.model_copy(update={"properties": attrs}))
    return Ontology(
        entities=entities,
        relations=base.relations,
        tables=build_continuity_table_mappings() if include_tables else [],
    )


def sdk_ontology_version(version: str) -> Ontology:
    if version == "v1":
        return build_sdk_ontology()
    if version == "v2":
        return build_sdk_ontology_v2()
    if version == "v3":
        return build_sdk_ontology_v3()
    raise ValueError(f"unknown SDK ontology version: {version}")
