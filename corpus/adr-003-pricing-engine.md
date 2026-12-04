# ADR-003: Extract pricing logic from Checkout into a Pricing Engine component

- Status: accepted
- Date: 2026-10-20
- Deciders: Payments team

## Context

Pricing rules — discounts, tax, shipping — have grown inside the Checkout
service to the point where every pricing change requires a full Checkout
deploy and a full regression pass over order placement. The Payments team
wants pricing to evolve independently of checkout flow changes.

## Decision

Pricing logic moves out of Checkout into a dedicated Pricing Engine component.

- The Pricing Engine reads from the Product Catalog DB datastore.
- Checkout depends on the Pricing Engine.
- The Payments team owns the Pricing Engine.

This decision affects the Pricing Engine component.

## Consequences

Pricing changes ship without a Checkout deploy. Checkout now has one more
runtime dependency, so Pricing Engine outages surface as checkout failures;
the Payments team pages on both. The extraction happened behind the same
checkout API, so no client-facing contract changed.
