# syntax=docker/dockerfile:1
FROM python:3.12-slim

WORKDIR /app
COPY --from=ghcr.io/astral-sh/uv:0.9.26 /uv /usr/local/bin/uv

COPY pyproject.toml uv.lock README.md ./
COPY src ./src

RUN uv sync --frozen --no-editable

ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8080

# The API binds API_HOST (127.0.0.1 by default; the compose files set 0.0.0.0
# inside the container network).
CMD ["ontology", "serve"]
