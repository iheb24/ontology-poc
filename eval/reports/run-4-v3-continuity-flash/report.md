# Stage-2 Continuity Challenge: api_gemini_flash

- Status: **COMPLETE**
- Model: `gemini-3.6-flash`
- Judge mode: `ontology_norm`
- Original curated aliases: `False`

## Pillar Summary

| Arm | Pillar | Passed | Pass Rate | Mean Fact Recall | Mean Latency (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| original_graph_continuity | global_cypher | 3/5 | 0.60 | 0.70 | 5805.4 |
| original_graph_continuity | structured_join | 3/4 | 0.75 | 0.88 | 8899.3 |
| original_graph_continuity | evolution_lifecycle | 4/4 | 1.00 | 1.00 | 6287.9 |
| original_graph_continuity | agentic_toolkit | 2/3 | 0.67 | 0.87 | 6199.6 |
| **original_graph_continuity** | **ALL** | **12/16** | **0.75** | n/a | n/a |
| sdk_continuity | global_cypher | 5/5 | 1.00 | 1.00 | 13819.2 |
| sdk_continuity | structured_join | 4/4 | 1.00 | 1.00 | 16769.8 |
| sdk_continuity | evolution_lifecycle | 4/4 | 1.00 | 1.00 | 19741.5 |
| sdk_continuity | agentic_toolkit | 3/3 | 1.00 | 1.00 | 15284.5 |
| **sdk_continuity** | **ALL** | **16/16** | **1.00** | n/a | n/a |

## Evolution & Lifecycle Telemetry

- `add_attribute(dry_run=True)` chunks in scope: `103`
- `add_attribute(dry_run=False)` chunks scanned: `103`
- Deleted document surviving chunks: `0`

## Question Results

| ID | Pillar | Arm | Passed | Recall | Forbidden Hits |
| --- | --- | --- | --- | ---: | --- |
| cb-agg-01 | global_cypher | original_graph_continuity | FAIL | 0.50 | n/a |
| cb-agg-02 | global_cypher | original_graph_continuity | PASS | 1.00 | n/a |
| cb-agg-03 | global_cypher | original_graph_continuity | PASS | 1.00 | n/a |
| cb-agg-04 | global_cypher | original_graph_continuity | PASS | 1.00 | n/a |
| cb-agg-05 | global_cypher | original_graph_continuity | FAIL | 0.00 | n/a |
| cb-join-01 | structured_join | original_graph_continuity | FAIL | 0.50 | n/a |
| cb-join-02 | structured_join | original_graph_continuity | PASS | 1.00 | n/a |
| cb-join-03 | structured_join | original_graph_continuity | PASS | 1.00 | n/a |
| cb-join-04 | structured_join | original_graph_continuity | PASS | 1.00 | n/a |
| cb-evo-01 | evolution_lifecycle | original_graph_continuity | PASS | 1.00 | n/a |
| cb-agent-01 | agentic_toolkit | original_graph_continuity | FAIL | 0.60 | n/a |
| cb-agent-02 | agentic_toolkit | original_graph_continuity | PASS | 1.00 | n/a |
| cb-agent-03 | agentic_toolkit | original_graph_continuity | PASS | 1.00 | n/a |
| cb-evo-02 | evolution_lifecycle | original_graph_continuity | PASS | 1.00 | n/a |
| cb-evo-03 | evolution_lifecycle | original_graph_continuity | PASS | 1.00 | n/a |
| cb-evo-04 | evolution_lifecycle | original_graph_continuity | PASS | 1.00 | n/a |
| cb-agg-01 | global_cypher | sdk_continuity | PASS | 1.00 | n/a |
| cb-agg-02 | global_cypher | sdk_continuity | PASS | 1.00 | n/a |
| cb-agg-03 | global_cypher | sdk_continuity | PASS | 1.00 | n/a |
| cb-agg-04 | global_cypher | sdk_continuity | PASS | 1.00 | n/a |
| cb-agg-05 | global_cypher | sdk_continuity | PASS | 1.00 | n/a |
| cb-join-01 | structured_join | sdk_continuity | PASS | 1.00 | n/a |
| cb-join-02 | structured_join | sdk_continuity | PASS | 1.00 | n/a |
| cb-join-03 | structured_join | sdk_continuity | PASS | 1.00 | n/a |
| cb-join-04 | structured_join | sdk_continuity | PASS | 1.00 | n/a |
| cb-evo-01 | evolution_lifecycle | sdk_continuity | PASS | 1.00 | n/a |
| cb-agent-01 | agentic_toolkit | sdk_continuity | PASS | 1.00 | n/a |
| cb-agent-02 | agentic_toolkit | sdk_continuity | PASS | 1.00 | n/a |
| cb-agent-03 | agentic_toolkit | sdk_continuity | PASS | 1.00 | n/a |
| cb-evo-02 | evolution_lifecycle | sdk_continuity | PASS | 1.00 | n/a |
| cb-evo-03 | evolution_lifecycle | sdk_continuity | PASS | 1.00 | n/a |
| cb-evo-04 | evolution_lifecycle | sdk_continuity | PASS | 1.00 | n/a |
