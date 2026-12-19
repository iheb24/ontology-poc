# Stage-2 Continuity Challenge: local_openai

- Status: **RECOVERED**
- Model: `mlx-community/Qwen3-14B-4bit`
- Judge mode: `ontology_norm`
- Original curated aliases: `False`

## Pillar Summary

| Arm | Pillar | Passed | Pass Rate | Mean Fact Recall | Mean Latency (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| original_graph_continuity | global_cypher | 3/5 | 0.60 | 0.70 | 22107.8 |
| original_graph_continuity | structured_join | 2/4 | 0.50 | 0.69 | 41959.3 |
| original_graph_continuity | evolution_lifecycle | 3/4 | 0.75 | 0.75 | 33679.6 |
| original_graph_continuity | agentic_toolkit | 3/3 | 1.00 | 1.00 | 30985.0 |
| **original_graph_continuity** | **ALL** | **11/16** | **0.69** | n/a | n/a |
| sdk_continuity | global_cypher | 0/5 | 0.00 | 0.25 | 84542.6 |
| sdk_continuity | structured_join | 1/4 | 0.25 | 0.73 | 72426.8 |
| sdk_continuity | evolution_lifecycle | 3/4 | 0.75 | 0.94 | 89740.5 |
| sdk_continuity | agentic_toolkit | 0/3 | 0.00 | 0.72 | 148650.1 |
| **sdk_continuity** | **ALL** | **4/16** | **0.25** | n/a | n/a |

## Evolution & Lifecycle Telemetry

- `add_attribute(dry_run=True)` chunks in scope: `unavailable`
- `add_attribute(dry_run=False)` chunks scanned: `unavailable`
- Deleted document surviving chunks: `0`

## Question Results

| ID | Pillar | Arm | Passed | Recall | Forbidden Hits |
| --- | --- | --- | --- | ---: | --- |
| cb-agg-01 | global_cypher | original_graph_continuity | FAIL | 0.50 | n/a |
| cb-agg-02 | global_cypher | original_graph_continuity | PASS | 1.00 | n/a |
| cb-agg-03 | global_cypher | original_graph_continuity | PASS | 1.00 | n/a |
| cb-agg-04 | global_cypher | original_graph_continuity | PASS | 1.00 | n/a |
| cb-agg-05 | global_cypher | original_graph_continuity | FAIL | 0.00 | n/a |
| cb-join-01 | structured_join | original_graph_continuity | FAIL | 0.25 | n/a |
| cb-join-02 | structured_join | original_graph_continuity | PASS | 1.00 | n/a |
| cb-join-03 | structured_join | original_graph_continuity | FAIL | 0.50 | n/a |
| cb-join-04 | structured_join | original_graph_continuity | PASS | 1.00 | n/a |
| cb-evo-01 | evolution_lifecycle | original_graph_continuity | PASS | 1.00 | n/a |
| cb-agent-01 | agentic_toolkit | original_graph_continuity | PASS | 1.00 | n/a |
| cb-agent-02 | agentic_toolkit | original_graph_continuity | PASS | 1.00 | n/a |
| cb-agent-03 | agentic_toolkit | original_graph_continuity | PASS | 1.00 | n/a |
| cb-evo-02 | evolution_lifecycle | original_graph_continuity | PASS | 1.00 | n/a |
| cb-evo-03 | evolution_lifecycle | original_graph_continuity | PASS | 1.00 | n/a |
| cb-evo-04 | evolution_lifecycle | original_graph_continuity | FAIL | 0.00 | n/a |
| cb-agg-01 | global_cypher | sdk_continuity | FAIL | 0.00 | n/a |
| cb-agg-02 | global_cypher | sdk_continuity | FAIL | 0.25 | n/a |
| cb-agg-03 | global_cypher | sdk_continuity | FAIL | 0.67 | n/a |
| cb-agg-04 | global_cypher | sdk_continuity | FAIL | 0.33 | n/a |
| cb-agg-05 | global_cypher | sdk_continuity | FAIL | 0.00 | n/a |
| cb-join-01 | structured_join | sdk_continuity | FAIL | 0.50 | n/a |
| cb-join-02 | structured_join | sdk_continuity | FAIL | 0.67 | n/a |
| cb-join-03 | structured_join | sdk_continuity | PASS | 1.00 | n/a |
| cb-join-04 | structured_join | sdk_continuity | FAIL | 0.75 | n/a |
| cb-evo-01 | evolution_lifecycle | sdk_continuity | FAIL | 0.75 | n/a |
| cb-agent-01 | agentic_toolkit | sdk_continuity | FAIL | 0.80 | n/a |
| cb-agent-02 | agentic_toolkit | sdk_continuity | FAIL | 0.60 | n/a |
| cb-agent-03 | agentic_toolkit | sdk_continuity | FAIL | 0.75 | n/a |
| cb-evo-02 | evolution_lifecycle | sdk_continuity | PASS | 1.00 | n/a |
| cb-evo-03 | evolution_lifecycle | sdk_continuity | PASS | 1.00 | n/a |
| cb-evo-04 | evolution_lifecycle | sdk_continuity | PASS | 1.00 | n/a |

## Recovery and Technical Validation

- All 32 unique arm/question rows are present; row errors and provider errors are both zero.
- The process failed only during final metadata serialization. This report is **recovered**, not a normal complete run.
- Golden answer grades were recomputed from the saved answers without changing the benchmark.
- Read-only graph checks passed for ADR-017, Checkout SLO 250, both structured tables, their Checkout/Orders values, and zero deleted documents/chunks.
- Operational log: 93 schema-pruning messages, 2 multi-label-name messages, and 1 non-transient Cypher failure. See `operator.log`.
- SDK return counters lost in the serialization failure are marked unavailable, not reconstructed.
