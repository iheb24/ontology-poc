# Fulfillment

Fulfillment coordinates warehouse picking, carrier rate quoting, and parcel dispatch.

- Owner: Logistics team
- Tier: critical

## Overview

Fulfillment turns confirmed orders into warehouse pick tickets and carrier shipping labels. The Logistics team owns Fulfillment and manages its release train.

## Dependencies

- Fulfillment depends on the Shipping Estimator component for carrier delivery quotes.
- Fulfillment depends on the Inventory service for stock allocation checks.
- Fulfillment reads from the Orders DB datastore.

## Operations

On-call: Logistics team, 24/7 during peak retail promotions. Deploys: daily outside freeze windows.
SLO: p99 under 450 ms for shipment label creation and 99.9% monthly availability. Runbook highlights: if carrier quotes time out or show stale rates, inspect the Shipping Estimator component first.
