"""Static surface-form → canonical entity ID table.

Aligned with the synthetic seed corpus in `corpus/`: alias targets are the
canonical IDs the ingestion pipeline actually produces (name-derived slugs).
`resolve()` is the seam the entity linker builds on: canonical-ID passthrough
plus alias lookup.
"""

import re

from ontology.ontology.types import EntityType

ALIASES: dict[str, str] = {
    # services
    "checkout": "service:checkout",
    "checkout service": "service:checkout",
    "api gateway": "service:api-gateway",
    "gateway": "service:api-gateway",
    "recommendations": "service:recommendations",
    "recommendations service": "service:recommendations",
    "inventory": "service:inventory",
    "inventory service": "service:inventory",
    "notifications": "service:notifications",
    "notifications service": "service:notifications",
    "search": "service:search",
    "search service": "service:search",
    "order history": "service:order-history",
    "order history service": "service:order-history",
    "billing": "service:billing",
    "billing service": "service:billing",
    "fulfillment": "service:fulfillment",
    "fulfillment service": "service:fulfillment",
    "fraud": "service:fraud",
    "fraud service": "service:fraud",
    "analytics": "service:analytics",
    "analytics service": "service:analytics",
    # components
    "session cache": "component:session-cache",
    "cache": "component:session-cache",
    "pricing engine": "component:pricing-engine",
    "outbox relay": "component:outbox-relay",
    "relay": "component:outbox-relay",
    "search indexer": "component:search-indexer",
    "indexer": "component:search-indexer",
    "stock reservation worker": "component:stock-reservation-worker",
    "reservation worker": "component:stock-reservation-worker",
    "email renderer": "component:email-renderer",
    "tax calculator": "component:tax-calculator",
    "shipping estimator": "component:shipping-estimator",
    "fraud scorer": "component:fraud-scorer",
    "event warehouse loader": "component:event-warehouse-loader",
    "warehouse loader": "component:event-warehouse-loader",
    # datastores
    "orders db": "datastore:orders-db",
    "orders database": "datastore:orders-db",
    "sessions redis": "datastore:sessions-redis",
    "redis": "datastore:sessions-redis",
    "session store": "datastore:sessions-redis",
    "product catalog db": "datastore:product-catalog-db",
    "product catalog": "datastore:product-catalog-db",
    "catalog database": "datastore:product-catalog-db",
    "inventory db": "datastore:inventory-db",
    "inventory database": "datastore:inventory-db",
    "notifications queue": "datastore:notifications-queue",
    "queue": "datastore:notifications-queue",
    "search index": "datastore:search-index",
    "events stream": "datastore:events-stream",
    "event stream": "datastore:events-stream",
    "stream": "datastore:events-stream",
    "ledger db": "datastore:ledger-db",
    "ledger database": "datastore:ledger-db",
    "carrier rates db": "datastore:carrier-rates-db",
    "carrier rates database": "datastore:carrier-rates-db",
    "risk rules db": "datastore:risk-rules-db",
    "risk rules database": "datastore:risk-rules-db",
    "analytics warehouse": "datastore:analytics-warehouse",
    # teams
    "payments": "team:payments",
    "payments team": "team:payments",
    "platform": "team:platform",
    "platform team": "team:platform",
    "logistics": "team:logistics",
    "logistics team": "team:logistics",
    "growth": "team:growth",
    "growth team": "team:growth",
    "finance": "team:finance",
    "finance team": "team:finance",
    "trust": "team:trust",
    "trust team": "team:trust",
    # incidents
    "inc-001": "incident:inc-001",
    "checkout latency incident": "incident:inc-001",
    "inc-002": "incident:inc-002",
    "pricing errors incident": "incident:inc-002",
    "inc-003": "incident:inc-003",
    "stale search incident": "incident:inc-003",
    "inc-004": "incident:inc-004",
    "inc-005": "incident:inc-005",
    "oversell incident": "incident:inc-005",
    "inc-006": "incident:inc-006",
    "order history gap": "incident:inc-006",
    "inc-007": "incident:inc-007",
    "fraud timeout incident": "incident:inc-007",
    "inc-008": "incident:inc-008",
    "stale shipping quotes incident": "incident:inc-008",
    "inc-009": "incident:inc-009",
    "duplicate invoice incident": "incident:inc-009",
    "inc-010": "incident:inc-010",
    "warehouse lag incident": "incident:inc-010",
    # decisions
    "adr-001": "decision:adr-001",
    "cache decision": "decision:adr-001",
    "session cache decision": "decision:adr-001",
    "adr-002": "decision:adr-002",
    "cache fallback decision": "decision:adr-002",
    "adr-003": "decision:adr-003",
    "pricing engine decision": "decision:adr-003",
    "adr-004": "decision:adr-004",
    "outbox decision": "decision:adr-004",
    "adr-005": "decision:adr-005",
    "batch reindex decision": "decision:adr-005",
    "adr-006": "decision:adr-006",
    "reservation split decision": "decision:adr-006",
    "reservation split": "decision:adr-006",
    "adr-007": "decision:adr-007",
    "notifications queue decision": "decision:adr-007",
    "adr-008": "decision:adr-008",
    "streaming reindex decision": "decision:adr-008",
    "adr-009": "decision:adr-009",
    "adr-010": "decision:adr-010",
    "versioned discount rules": "decision:adr-010",
    "adr-011": "decision:adr-011",
    "tax calculator decision": "decision:adr-011",
    "adr-012": "decision:adr-012",
    "sync fraud screening decision": "decision:adr-012",
    "synchronous fraud screening": "decision:adr-012",
    "adr-013": "decision:adr-013",
    "async fraud fallback decision": "decision:adr-013",
    "adr-014": "decision:adr-014",
    "carrier rate caching decision": "decision:adr-014",
    "adr-015": "decision:adr-015",
    "warehouse cdc decision": "decision:adr-015",
    "adr-016": "decision:adr-016",
    "ledger immutability decision": "decision:adr-016",
}

_CANONICAL_ID = re.compile(r"^[a-z][a-z0-9]*:[a-z0-9][a-z0-9-]*$")


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def resolve(text: str) -> list[str]:
    """Map free text to canonical entity IDs.

    Order: canonical-ID passthrough, then alias-table lookup. Returns an
    empty list when nothing links — the caller simply skips the graph hop.
    """
    candidate = _normalize(text)
    if _CANONICAL_ID.match(candidate):
        type_part = candidate.split(":", 1)[0]
        return [candidate] if type_part in set(EntityType) else []
    hit = ALIASES.get(candidate)
    return [hit] if hit else []
