# Security Policy

## Reporting a vulnerability

Please do **not** open a public issue. Report vulnerabilities privately to
the repository owner — a GitHub private vulnerability report or a direct
message both work.

## Scope

ontology-poc is a proof of concept and is **not** hardened for multi-tenant
exposure:

- Inference and API endpoints bind to localhost or cluster-internal
  addresses only. No GPU-facing port is ever published on a public
  interface, and no configuration in this repo does so.
- Credentials live in `.env*` files that are gitignored. Only `*.example`
  files with placeholder values are committed; gitleaks enforces this in
  pre-commit and CI.
- The committed corpus is synthetic only.

If you deploy this beyond your own machine, treat authentication, network
segmentation, and tenant isolation as your own responsibility.
