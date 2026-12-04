# Contributing

## Dev setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev
uv run pre-commit install
uv run pytest
```

## Rules that get PRs rejected

- `uv run pre-commit run --all-files` must pass — black, flake8, gitleaks,
  and the standard hygiene hooks run in CI on every PR.
- **No secrets, ever.** `.env*` files are gitignored; only `*.example` files
  with obvious placeholders (`changeme`, `not-needed-local`) are committed.
- **No GPU or inference endpoint on a public interface.** Services bind to
  localhost or cluster-internal addresses only.
- Configuration is env-driven; `config.py` (pydantic-settings) is the only
  place that reads the environment. No hardcoded hosts, ports, model names,
  or credentials in source.
- The committed corpus is synthetic only — real infrastructure documents,
  manifests, or post-mortems never enter the repo.

## Style

Python 3.12+, black at line length 100, flake8 at max line length 100
(`E203`/`W503` ignored for black compatibility). Run everything through
pre-commit rather than invoking tools by hand.
