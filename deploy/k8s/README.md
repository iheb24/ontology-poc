# deploy/k8s — Kubernetes skeleton (v2 starting point, NOT production)

This directory documents the mechanical mapping from the Compose services to
Kubernetes objects, so the v2 work is assembly rather than design. It is
deliberately minimal (decision D4): no Helm chart, no autoscaling, no TLS
ingress, no multi-replica FalkorDB.

## Compose → Kubernetes mapping

| Compose service | Kubernetes object |
| --- | --- |
| `falkordb` | StatefulSet + headless Service (`falkordb-statefulset.yaml`), PVC at `/var/lib/falkordb/data` |
| `qdrant` | StatefulSet + headless Service (`qdrant-statefulset.yaml`), PVC at `/qdrant/storage` |
| `api` | Deployment + ClusterIP Service (`api-deployment.yaml`) |
| `ingest` | CronJob (`ingest-cronjob.yaml`) — idempotent re-ingestion on a schedule |
| `.env.cloud` | ConfigMap `ontology-config` (non-secret keys) + Secret `ontology-secrets` |

## Not here on purpose

- **Inference.** The PoC never manages GPUs in the cloud: set
  `OPENAI_BASE_URL` in the ConfigMap to your existing cluster-internal
  OpenAI-compatible gateway (the vllm-gke Envoy gateway or equivalent).
  Nothing GPU-facing is exposed publicly.
- **Embeddings/reranker.** Point `EMBED_TEI_URL` / `RERANK_TEI_URL` at your
  existing TEI services and set the backends to `tei_http`.
- **Corpus.** The ingest CronJob expects a corpus PVC (`ontology-corpus`);
  provide it from your document pipeline.

## Try it (once the images and secrets exist)

```bash
kubectl create namespace ontology   # or apply namespace.yaml
kubectl -n ontology create configmap ontology-config --from-env-file=<non-secret env>
kubectl -n ontology create secret generic ontology-secrets \
  --from-literal=falkordb-password=... --from-literal=falkordb-redis-args="--requirepass ... --appendonly yes"
kubectl apply -f deploy/k8s/
kubectl -n ontology port-forward svc/ontology-api 8080:8080
```
