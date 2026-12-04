# ADR-013: Add asynchronous risk fallback to the Fraud Scorer

- Status: accepted
- Date: 2026-10-16
- Deciders: Trust team
- Supersedes: ADR-012
- Mitigates: INC-007

## Context

INC-007 demonstrated that synchronous Risk Rules DB slowdowns block Checkout end to end. Blocking legitimate customers during database contention proved costlier than a bounded post-auth review window.

## Decision

ADR-013 supersedes ADR-012 and mitigates INC-007. When the Risk Rules DB exceeds a 120 ms deadline, the Fraud Scorer falls back to cached heuristic scoring and queues full verification asynchronously.

This decision affects the Fraud Scorer component.

## Consequences

Checkout keeps completing orders during Risk Rules DB degradation. Orders scored via heuristic fallback enter an asynchronous post-capture review queue monitored by the Trust team.
