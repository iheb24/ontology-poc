# ADR-012: Enforce synchronous fraud screening on Checkout via Fraud Scorer

- Status: accepted
- Date: 2026-10-08
- Deciders: Trust team

## Context

Chargeback losses climbed during autumn promotions because risky orders were only flagged asynchronously after payment capture. The Trust team proposed inline risk scoring before payment authorization.

## Decision

Checkout calls the Fraud Scorer component synchronously before submitting a payment capture request.

- Checkout depends on the Fraud Scorer.
- The Fraud Scorer reads from the Risk Rules DB datastore.
- The Trust team owns the Fraud Scorer and the Risk Rules DB datastore.

This decision affects the Fraud Scorer component.

## Consequences

High-risk orders are blocked before capture, reducing chargebacks. However, Checkout request latency is now directly coupled to Fraud Scorer and Risk Rules DB availability.
