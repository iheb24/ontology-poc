# ontology-poc

> **Ontology-driven GraphRAG proof of concept** — a small, strictly-typed
> knowledge graph layered on top of hybrid vector search, so that questions
> requiring two or three logical hops stop failing the way flat vector RAG
> does. It runs identically on a MacBook, a Linux GPU server, and Kubernetes.

**Status:** PoC complete through Phase 6 — repo hygiene, ontology, adapters,
ingestion + hardened seed corpus, retrieval API, evaluation harness, and
deployment packaging are all in place. See the evaluation verdict in
`eval/reports/`.

## The problem

Classic vector RAG turns every document chunk into a point in space and
retrieves whatever sits closest to your question. That works when the answer
lives in one passage — and fails when the answer is spread across two or
three documents connected by a chain:

> "Which service was hurt by the decision that changed how sessions are
> cached, and which team owns it?"

A flat search finds *a* passage about caching or *a* passage about the
service, but rarely the chain: decision → affected component → service →
owning team. Ontology keeps that chain explicitly, as a graph.

## How it works

1. **Ingestion** — documents are split into structure-aware chunks; a local
   LLM extracts simple facts as structured output, validated against a fixed
   ontology. Facts go into **FalkorDB** (graph), chunk vectors into
   **Qdrant** (dense + BM25 sparse). Re-ingestion is idempotent: a changed
   document's old edges and chunks are deleted before the new ones land.
2. **Retrieval** — deterministic, no LLM until the end: entity linking →
   1–2 hop parameterized Cypher on the graph → hybrid RRF search in Qdrant →
   dedupe → cross-encoder rerank → only then does the LLM write an answer,
   with citations to the exact source passages.
3. **Evaluation** — a golden dataset (single-hop, multi-hop, out-of-scope)
   with an A/B toggle (`mode=hybrid` vs `mode=ontology_graph`) so the graph
   has to *measurably* earn its place. If it doesn't beat plain hybrid
   search on multi-hop questions, the PoC has failed honestly.

## The ontology

A typed shopping list, not the Semantic Web — no OWL/RDF/SPARQL. The LLM may
*propose* anything; the ontology *disposes*.

- **Entity types:** `service`, `component`, `datastore`, `team`, `incident`,
  `decision`
- **Predicates:** `depends_on`, `owns`, `reads_from`, `writes_to`,
  `caused_by`, `mitigated_by`, `supersedes`, `affects`
- Enforced in Pydantic via an `ALLOWED_TRIPLES` whitelist; every edge carries
  provenance (the exact chunk and document it came from).

## Stack

| Layer | Choice |
| --- | --- |
| Language / packaging | Python 3.12+, uv, FastAPI, Pydantic v2, pytest |
| Graph store | FalkorDB (edges carry chunk-level provenance) |
| Vector store | Qdrant (dense + BM25 sparse, RRF fusion) |
| LLM | Any OpenAI-compatible endpoint — vllm-metal on Apple Silicon, vLLM CUDA on GPU servers |
| Embeddings / reranker | FastEmbed (in-process ONNX) locally, TEI over HTTP on servers — behind one adapter interface |

## Runs the same everywhere

MacBook (Apple Silicon) · Linux GPU server · Kubernetes — same container
images, same application code. Only environment variables and the
orchestration wrapper change. The LLM, embedder, reranker, and stores all
sit behind interfaces selected by configuration.

## Where the docs live

Deployment packaging (Compose + Kubernetes skeleton) is documented in
[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) and
[deploy/k8s/README.md](deploy/k8s/README.md).

## Quickstart (local, Apple Silicon)

Requires: uv, a container runtime (Podman or Docker), and
[vllm-metal](https://github.com/vllm-project/vllm-metal) for host-native
inference.

```bash
# 1. Serve the LLM on the host (bound to LAN for container access; keep it
#    off public interfaces):
vllm serve mlx-community/Qwen3-14B-4bit \
  --host 0.0.0.0 --gpu-memory-utilization 0.55 --max-model-len 8192

# 2. Configure and start the stack:
cp .env.local.example .env.local
podman compose up -d --build        # or: docker compose up -d --build

# 3. Ingest the seed corpus (one-shot profile):
podman compose --profile ingest run --rm ingest
#    (docker compose: docker compose run --rm ingest)

# 4. Ask a multi-hop question:
curl -X POST http://127.0.0.1:8080/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "which incident was caused by the cache decision?", "mode": "ontology_graph"}'
```

FalkorDB Browser is at `http://localhost:3000`. GPU-server and Kubernetes
paths are in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## License

MIT — see [LICENSE](LICENSE).

## Evaluation

With the stores up and the LLM serving:

```bash
uv run python eval/run_eval.py --with-chat   # ingests corpus, benchmarks both modes + /chat
```

writes a markdown report to `eval/reports/` comparing `hybrid` vs
`ontology_graph` on hit@5, MRR, evidence coverage, latency, `/chat` factual
accuracy, and extraction health.

Current result on the 52-document synthetic corpus (218 chunks, 52 golden
questions: 20 single-hop, 25 multi-hop, 7 out-of-scope) using
`mlx-community/Qwen3-14B-4bit`: **PASS** — `ontology_graph` beats `hybrid`
across every multi-hop retrieval metric (hit@5 `0.88` vs `0.84`, MRR `0.79` vs
`0.76`, coverage@5 `0.68` vs `0.65`) and end-to-end `/chat` factual accuracy
(`92%` vs `84%`), with zero single-hop regression (`1.00` hit@5 / `0.97` MRR
both), `86%` out-of-scope abstention, and `0` extraction failures (`173`
accepted / `210` rejected triples). Full numbers and history in `eval/reports/`.

## Ontology Evolution and FalkorDB GraphRAG-SDK Benchmark

The `sdk_comparison/` subproject benchmarks `graphrag-sdk==1.7.1` on FalkorDB without modifying root `pyproject.toml` or `uv.lock`. Across four controlled runs, the ontology evolved from bare labels (`v1`) to explicit negative boundaries and directional rules (`v2`), and finally to typed attributes and declarative CSV `TableMapping` definitions (`v3`).

- **Day-1 52-question matrix (`local_openai`, `Qwen3-14B-4bit`, `v2`):** Adding `OntologyNormalizedJudge` dropped deduplication judge prompt tokens from `102,986` to `0`, and subclassing `MultiPathRetrieval` (`src/ontology/sdk_comparison/retrieval_fix.py`) lifted multi-hop `hit@5` from `0.76` to `0.88` (answer accuracy `72%` to `84%`) on the same SDK graph.
- **Stage-2 16-question Day-2 Continuity (`api_gemini_flash`, `gemini-3.6-flash`, `v3`):** With table-first ingestion, a 6-step `GraphRAGToolkit` budget, and `2048`-token reasoning headroom, `sdk_continuity` scored **`16/16` (`1.00`)** versus **`12/16` (`0.75`)** for the deterministic baseline with curated aliases disabled (`0` errors, `0` retries, `3/3` citation-grounded 5-hop traces, `cached_chunks: 3` on Day-2 doc update, and `0` surviving deleted chunks).

See [docs/GRAPHRAG_SDK_BENCHMARK.md](docs/GRAPHRAG_SDK_BENCHMARK.md) and the latest report at [eval/reports/run-4-v3-continuity-flash/report.md](eval/reports/run-4-v3-continuity-flash/report.md).
