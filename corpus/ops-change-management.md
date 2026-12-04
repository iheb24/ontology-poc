# Change Management Policy

Release hygiene and rollback standards for production services and datastores.

## Progressive Rollouts

Production service deployments roll out to 5% canary traffic for at least 10 minutes before proceeding to 50% and 100%. Canary metrics track error rate, p99 latency, and saturation.

## Schema Changes

Database schema migrations must remain backward-compatible across two consecutive application releases. Destructive column drops require a separate cleanup deployment after old pods drain.

## Rollback Authority

Any on-call engineer may trigger an immediate rollback without manager approval if error rates breach twice the baseline for three consecutive minutes.
