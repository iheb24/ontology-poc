# API Gateway

The API Gateway is the single entry point for all client traffic.

- Owner: Platform team
- Tier: critical

## Overview

The API Gateway terminates TLS, authenticates requests, applies rate limits,
and routes traffic to internal services. The Platform team owns the API
Gateway.

## Dependencies

- The API Gateway depends on the Checkout service for all order placement
  flows.

## Operations

On-call: Platform team, 24/7. Rate-limit policy lives in the gateway config
repo. Any Checkout degradation shows up at the gateway first, so gateway
dashboards are the fastest proxy for checkout health.
