# FalkorDB GraphRAG-SDK Benchmark

This document summarizes the controlled comparison between the original deterministic GraphRAG pipeline and `graphrag-sdk==1.7.1` on FalkorDB, executed inside the isolated `sdk_comparison/` uv subproject. Root dependencies (`pyproject.toml` and `uv.lock`) remain unchanged.

## Ontology Evolution (`v1` to `v3`)

All translated SDK ontologies live in [src/ontology/sdk_comparison/schema.py](../src/ontology/sdk_comparison/schema.py):

1. **`v1` (`build_sdk_ontology`)**: Direct translation of the original 6 entity types, 8 predicates, and 22 allowed directional patterns with short one-line descriptions.
2. **`v2` (`build_sdk_ontology_v2`)**: Added explicit negative boundaries, canonical ID rules (`INC-001`, `ADR-001`), and strict directional rules on every entity and relation description, paired with `OntologyNormalizedJudge` (`src/ontology/sdk_comparison/judges.py`) and raw section chunking (`--chunk-mode raw`).
3. **`v3` (`build_sdk_ontology_v3`)**: Added typed entity `Attribute` definitions (`Service.tier`, `Service.slo_p99_ms`, `Incident.severity`, `Incident.duration_minutes`, `Incident.incident_date`, `Decision.status`, `Decision.decision_date`) plus declarative `TableMapping` definitions for `service_catalog.csv` and `datastore_inventory.csv`.

## Benchmark Suites

### Day-1 Direct Matrix (52 Questions)

Executed with `eval/run_sdk_eval.py` against the 52-document synthetic corpus (218 chunks, 20 single-hop, 25 multi-hop, 7 out-of-scope questions):

- `original_hybrid_fresh`: Qdrant dense + BM25 RRF + cross-encoder reranking.
- `original_graph_fresh`: Deterministic entity linking + parameterized 1 to 2 hop Cypher + provenance and bridge expansion.
- `sdk_multipath`: `GraphRAG-SDK` default `MultiPathRetrieval` (`enable_cypher=False`).
- `sdk_passages`: `GraphRAG-SDK` chunk-only retrieval path (`{"chunks"}`).
- Diagnostic ablations (`--include-ablations`): `original_graph_no_aliases`, `sdk_multipath_boosted` (`GraphBoostedMultiPathRetrieval` in `src/ontology/sdk_comparison/retrieval_fix.py`), and `sdk_native_completion`.

### Stage-2 Day-2 Continuity Benchmark (16 Questions)

Executed with `eval/run_sdk_continuity.py` against `eval/continuity_benchmark.jsonl` with static curated aliases disabled (`use_curated_aliases=False`) and the baseline arm receiving CSV rows rendered as clean Markdown tables:

- **`global_cypher` (5 questions)**: Corpus-wide counts, filters, and sums (`enable_cypher=True`).
- **`structured_join` (4 questions)**: Joining `service_catalog.csv` and `datastore_inventory.csv` onto prose entities via `TableMapping`.
- **`evolution_lifecycle` (4 questions)**: Surgical `rag.add_attribute("Service", slo_p99_ms)` backfill with `dry_run=True` scope preview, followed by `rag.apply_changes(added=..., modified=..., deleted=..., cache_unchanged_chunks=True)` for Day-2 updates and zero-orphan document deletion.
- **`agentic_toolkit` (3 questions)**: Bounded read-only `GraphRAGToolkit` investigation loops (`max_steps=6`) with deterministic `check_citations` grounding checks.

## Benchmark Run Summary

| Run | Ontology | Track / Model | Suite | SDK Result | Baseline Result | Report |
| --- | --- | --- | --- | --- | --- | --- |
| Run 1 | `v1` | `local_qwen` (`mlx-community/Qwen3-14B-4bit`) | Day-1 (52 Qs) | `48%` multi-hop acc (`hit@5` `0.48`), `102,986` judge prompt tokens | `92%` multi-hop acc (`hit@5` `0.88`) | [report.md](../eval/reports/run-1-v1-baseline/report.md) |
| Run 2 | `v2` | `local_openai` (`mlx-community/Qwen3-14B-4bit`) | Day-1 + ablations (52 Qs) | `72%` acc (`hit@5` `0.76`), boosted `84%` (`hit@5` `0.88`), `0` judge tokens | `92%` multi-hop acc (`hit@5` `0.88`) | [report.md](../eval/reports/run-2-v2-semantic-boundaries/report.md) |
| Run 3 | `v3` | `local_openai` (`mlx-community/Qwen3-14B-4bit`) | Stage-2 Continuity (16 Qs) | `4/16` (`25%`), `0.94` lifecycle recall, `0` deleted surviving chunks | `11/16` (`69%`) | [report.md](../eval/reports/run-3-v3-continuity-local/report.md) |
| Run 4 | `v3` | `api_gemini_flash` (`gemini-3.6-flash`) | Stage-2 Continuity (16 Qs) | **`16/16` (`100%`)**, `3/3` grounded citations, `0` errors | `12/16` (`75%`) | [report.md](../eval/reports/run-4-v3-continuity-flash/report.md) |

## Key Engineering Fixes Across Runs

1. **Raw section chunking (`--chunk-mode raw`)**: Removes file-path prefixes (`corpus/...md > Heading`) before GLiNER extraction while keeping exact 218-chunk mapping.
2. **Cross-encoder provenance boosting (`GraphBoostedMultiPathRetrieval`)**: Subclasses `MultiPathRetrieval` to replace raw cosine union sorting with `bge-reranker-base` plus Bayesian log-odds boosts on 1-hop (`MENTIONED_IN`) and 2-hop (`RELATES -> MENTIONED_IN`) provenance chunks.
3. **Structured tables before prose**: `ContinuityRunner._run_sdk_arm()` ingests `service_catalog.csv` and `datastore_inventory.csv` before the 52 Markdown documents so `TableMapping` anchors `Service` and `Datastore` labels prior to NER extraction.
4. **Hop-aligned toolkit budget and thinking-token headroom**: `run_toolkit_agent()` defaults to `max_steps=6`, and non-extraction Gemini role output limits (`QUERY_KEYWORD`, `DESCRIPTION_SUMMARY`, `NATIVE_COMPLETION`) are set to `2048` tokens in `src/ontology/sdk_comparison/model_tracks.py`.

## Model Tracks and Commands

| Track (`--track`) | Endpoint and Auth | Model Selection | Default Concurrency |
| --- | --- | --- | --- |
| `local_qwen` | `OPENAI_BASE_URL` (local/private) | `mlx-community/Qwen3-14B-4bit` | `1` |
| `local_openai` | `OPENAI_BASE_URL` + `OPENAI_API_KEY` | `LLM_MODEL` from `.env.local` | `1` |
| `api_gemini_flash` | Google AI Studio (`GEMINI_API_KEY`) | `SDK_GEMINI_MODEL` (default `gemini-3.6-flash`) | `2` |

```bash
# 1. Start FalkorDB and Qdrant
podman compose up -d falkordb qdrant

# 2. Day-1 direct matrix with diagnostic ablations
uv --project sdk_comparison run python -m eval.run_sdk_eval \
  --track local_openai \
  --ontology-version v2 \
  --judge-mode ontology_norm \
  --chunk-mode raw \
  --gate-mode cross_encoder \
  --include-ablations

# 3. Stage-2 Day-2 Continuity benchmark on Gemini Flash
uv --project sdk_comparison run python -m eval.run_sdk_continuity \
  --track api_gemini_flash \
  --judge-mode ontology_norm \
  --max-concurrency 3
```

## Run Artifacts

Each run folder under `eval/reports/run-*/` preserves `report.md`, `report.json`, `questions.jsonl`, `usage.jsonl`, and operational logs/manifests with local machine paths sanitized.
