# Checkout

Checkout is the customer-facing order placement service.

- Owner: Payments team
- Tier: critical

## Overview

Checkout takes a cart to a placed order: it prices the cart, reserves
inventory, takes payment, and writes the order. The Payments team owns
Checkout and carries its pager.

## Dependencies

- Checkout depends on the Session Cache component for user session state.
- Checkout depends on the Pricing Engine component for price calculation.
- Checkout reads from the Orders DB datastore.
- Checkout writes to the Orders DB datastore.

## Operations

On-call: Payments team, business hours plus weekend rotation. Deploys: daily.
SLO: p99 under 250 ms for cart-to-order after ADR-017 sharding. Runbook highlights:
if session reads fail, check the Session Cache first; if prices look wrong,
check the Pricing Engine before touching payment code.
