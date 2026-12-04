# Notifications

The Notifications service delivers transactional email and push messages.

- Owner: Growth team
- Tier: standard

## Overview

Notifications handles order confirmations, shipping updates, and marketing
messages. The Growth team owns the Notifications service.

## Dependencies

- The Notifications service writes to the Notifications Queue datastore.
- The Notifications service depends on the Email Renderer component.
- The Growth team owns the Notifications Queue datastore.

## Operations

On-call: Growth team, business hours. Delivery problems show up first as
queue depth growth; the queue depth alarm is the primary health signal.
