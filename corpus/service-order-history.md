# Order History

The Order History service serves the customer's past-orders page.

- Owner: Platform team
- Tier: standard

## Overview

Order History answers "what did this customer order and when" with items,
prices, and delivery state. The Platform team owns the Order History service.

## Dependencies

- The Order History service reads from the Events Stream datastore.

## Operations

On-call: Platform team, business hours. The read model is eventually
consistent, so a short delay between checkout and the history page is
expected and documented for support.
