# Backup and Disaster Recovery

Recovery objectives and snapshot cadence for stateful datastores.

## Snapshot Schedule

Relational datastores take automated point-in-time WAL archives every 5 minutes plus daily encrypted snapshots replicated to a secondary region. Cache stores rely on AOF persistence where durability is required.

## Recovery Targets

Critical-tier transactional stores target an RPO under 5 minutes and an RTO under 30 minutes. Analytical warehouses target an RPO under 1 hour and an RTO under 4 hours.

## Quarterly Drills

Restore drills run once per quarter against isolated staging namespaces to verify checksum integrity and measure actual restore duration.
