# API Versioning Policy

How public APIs evolve without breaking clients.

## Rules

Public endpoints are versioned in the path and never change meaning within a
version. Additive changes (new optional fields, new endpoints) ship within
the current version. Removing or renaming a field requires a new version.

## Deprecation

A version entering deprecation gets twelve months of support with a sunset
header on every response. Clients get three direct contacts before the sunset
date: at announcement, at six months, and at thirty days out.

## Internal APIs

Internal APIs follow the same rules but with a three-month deprecation
window. Consumer-driven contract tests run in CI for every internal producer;
a broken contract blocks the producer's deploy.
