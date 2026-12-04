# ADR-010: Versioned discount rules

- Status: accepted
- Date: 2026-11-12
- Deciders: Payments team
- Mitigates: INC-002

## Context

INC-002 showed that caching discount rules by value is fragile: rule changes
had no version, so the cache could not tell a stale rule from a current one.

## Decision

Discount rules become versioned records. Rule consumers load the current
version and watch for version bumps instead of expiring cached values on a
timer.

ADR-010 mitigates INC-002.

- The Pricing Engine reads from the Product Catalog DB.

This decision affects the Pricing Engine component.

## Consequences

Rule changes propagate on publish without restarts or stale windows. Rule
authors must now bump a version explicitly, which the catalog editor enforces.
