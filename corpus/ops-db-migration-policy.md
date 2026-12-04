# Database Migration Policy

Operational rules for altering tables, indexes, and partitioned event logs without downtime.

## Lock Safety

Online index builds (`CONCURRENTLY`) are mandatory on tables exceeding 100,000 rows. Any migration acquiring an access-exclusive lock longer than 500 ms is automatically aborted by statement timeouts.

## Dual-Write Transitions

Table splits or storage-engine migrations use an outbox or shadow-write verification phase for at least 7 days before switching primary reads.

## Verification

Migration scripts run first against anonymized staging clones matching production row-count skew before entering the production release pipeline.
