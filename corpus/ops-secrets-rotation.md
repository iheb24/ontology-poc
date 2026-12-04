# Secrets and Credential Rotation

Lifecycle standards for service-to-service credentials, signing keys, and database passwords.

## Rotation Cadence

Database credentials and message-broker passwords rotate every 90 days via automated secret managers with dual-valid overlap windows so running services experience zero downtime.

## Emergency Revocation

Suspected credential exposure triggers immediate key revocation and an automated audit of access logs over the preceding 30 days.

## Prohibited Practices

Static credentials are never committed to source control, embedded in container images, or logged in structured error payloads.
