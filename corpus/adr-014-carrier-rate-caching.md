# ADR-014: Cache carrier rate tables inside the Shipping Estimator component

- Status: accepted
- Date: 2026-10-22
- Deciders: Logistics team

## Context

Calling external parcel carriers on every cart page load caused frequent rate-limit errors and unpredictable latency. The Logistics team chose to store pre-fetched rate matrices locally in a dedicated datastore.

## Decision

The Shipping Estimator component evaluates delivery costs from the Carrier Rates DB datastore rather than calling carriers live.

- Fulfillment depends on the Shipping Estimator.
- The Shipping Estimator reads from the Carrier Rates DB datastore.
- The Logistics team owns the Shipping Estimator and the Carrier Rates DB datastore.

This decision affects the Shipping Estimator component.

## Consequences

Rate lookups complete in under 20 ms without external network hops. Carrier tariff updates depend on scheduled refreshes into the Carrier Rates DB, so stale tables can misprice deliveries.
