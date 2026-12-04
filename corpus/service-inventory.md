# Inventory

The Inventory service tracks stock levels and availability.

- Owner: Logistics team
- Tier: critical

## Overview

Inventory answers "can we sell this item right now" for the storefront and
fulfillment. The Logistics team owns the Inventory service and carries its
pager.

## Dependencies

- The Inventory service reads from the Inventory DB datastore.
- The Inventory service depends on the Stock Reservation Worker component.
- The Logistics team owns the Inventory DB datastore.

## Operations

On-call: Logistics team, 24/7 during sale events. Availability reads dominate
traffic roughly 100:1 over reservation writes outside flash sales.
