# Deployment — local today, cloud later

The portability contract in one sentence: **application code never
changes between environments; only environment variables and the
orchestration wrapper do.**

## The three environments

| | Local dev (MacBook M4) | Linux GPU server | Cloud / Kubernetes |
| --- | --- | --- | --- |
| Orchestrator | Podman or Docker Compose | Docker Compose, `gpu` profile | GKE / EKS manifests |
| Graph DB | `falkordb/falkordb` (server + Browser UI :3000) | `falkordb/falkordb-server` + auth + AOF | FalkorDB StatefulSet + PVC |
| Vector DB | `qdrant/qdrant` | `qdrant/qdrant` + volume | Qdrant StatefulSet/PVC or Helm |
| LLM | host-native vllm-metal, `mlx-community/*-4bit` | `vllm/vllm-openai` CUDA container, AWQ/FP8 | existing OpenAI-compatible gateway (e.g. the vllm-gke Envoy gateway) |
| Embeddings / reranker | in-process ONNX (FastEmbed) | TEI containers (`embed-tei`, `rerank-tei`) | existing TEI services |
| Config | `.env.local` | `.env.server` | `.env.cloud` + Secrets |

## Running locally (the day-one path)

Prerequisites: macOS 15+ on Apple Silicon, Homebrew, Podman (or Docker
Desktop), uv.

```bash
# 1. Inference on the host (NOT in a container — Metal GPU is host-only).
brew tap vllm-project/vllm-metal https://github.com/vllm-project/vllm-metal
brew install vllm-project/vllm-metal/vllm-metal
# Bind 0.0.0.0 so containers can reach it; this stays on your machine's
# private interfaces — do not expose it beyond localhost/LAN.
vllm serve mlx-community/Qwen3-14B-4bit \
  --host 0.0.0.0 --gpu-memory-utilization 0.55 --max-model-len 8192

# 2. Configure. The API inside containers reaches the host via
#    host.containers.internal (Podman) or host.docker.internal (Docker).
cp .env.local.example .env.local
# OPENAI_BASE_URL=http://host.containers.internal:8000/v1

# 3. Stores + API.
podman compose up -d          # or: docker compose up -d

# 4. Ingest the seed corpus and ask something.
uv run ontology ingest ./corpus
uv run ontology serve        # or use the compose api service
curl -X POST localhost:8080/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "which incident was caused by the cache decision?", "mode": "ontology_graph"}'
```

FalkorDB Browser is on `http://localhost:3000` for graph inspection.

**Memory hygiene on 24 GB:** cap the Podman/Docker VM at 4–6 GB
(`podman machine init --memory 6144`) so vllm-metal keeps 12–14 GB of
unified memory. Keep the dev corpus at 20–50 documents to avoid thermal
throttling during batch extraction.

## Moving to a Linux GPU server (the middle step)

Same repo, same images, different profile:

```bash
cp .env.server.example .env.server   # CUDA model, TEI backends, passwords
docker compose --profile gpu --env-file .env.server up -d
```

Differences, all configuration: `falkordb-server` replaces the bundled
image (`REDIS_ARGS="--requirepass … --appendonly yes"`, volume at
`/var/lib/falkordb/data`), `vllm/vllm-openai` serves an AWQ/FP8
checkpoint on CUDA, `EMBEDDER_BACKEND=tei_http` and
`RERANKER_BACKEND=tei_http` point at the TEI containers.

## Moving to cloud Kubernetes (the v2 step)

The mapping is mechanical because services were designed for it:

1. **Images** — build the API image once, push to the registry; FalkorDB
   and Qdrant run as StatefulSets with PVCs (the `deploy/k8s` skeleton
   has the starting manifests).
2. **Inference** — point `OPENAI_BASE_URL` at the existing internal
   gateway (the vllm-gke Envoy gateway on GKE, or the equivalent internal
   endpoint on AWS). The PoC never manages GPUs in the cloud itself; it
   consumes the platform you already run. Nothing GPU-facing is exposed
   publicly — cluster-internal Service addresses only.
3. **Embeddings/reranker** — point the TEI URLs at the existing services.
4. **Config & secrets** — `.env.cloud` becomes a ConfigMap + Secret;
   the settings code does not change.
5. **Ingestion** — the CLI runs as a CronJob or a one-off Job using the
   same image.

What is deliberately NOT in v1: Helm charts, autoscaling, TLS ingress,
multi-replica FalkorDB. Those are v2 platform concerns, and the
`deploy/k8s/README.md` marks them as such.

## Portability checklist (run this before claiming parity)

- [ ] Same container image digest for the API on both environments
- [ ] `OPENAI_BASE_URL` + `LLM_MODEL` swapped via env only
- [ ] Embedder/reranker backend swapped via env only
- [ ] Same FalkorDB major version on both sides (Valkey vs Redis variant noted)
- [ ] Same Qdrant collection schema (created by the app, not by hand)
- [ ] Eval harness produces comparable reports on both environments
