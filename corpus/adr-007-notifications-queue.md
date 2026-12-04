# ADR-007: Send notifications through a queue instead of synchronous SMTP

- Status: accepted
- Date: 2026-09-11
- Deciders: Growth team

## Context

The Notifications service used to send email synchronously over SMTP. Provider
slowness showed up as request latency for whatever feature triggered a
notification.

## Decision

Notifications publishes messages to a Notifications Queue, and a dedicated
Email Renderer component renders and sends them asynchronously.

- The Notifications service writes to the Notifications Queue.
- The Notifications service depends on the Email Renderer.
- The Email Renderer reads from the Notifications Queue.

This decision affects the Notifications service.

## Consequences

Notification latency no longer leaks into user-facing requests. The accepted
risk: without retry limits, a provider outage can turn into a large backlog of
duplicate-prone messages. We accepted it because provider outages looked rare.
