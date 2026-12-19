# Controlled GraphRAG SDK comparison: local_openai

- Run status: **COMPLETE**
- Model: mlx-community/Qwen3-14B-4bit
- Original graph: `ontology_original_local_openai_20261216t165320z-8a383b64`
- SDK graph: `sdk_local_openai_primary_ontology_v2_ontology_norm_raw_20261216t165320z-8a383b64`

## Technical checks

| Check | Result |
| --- | --- |
| original_52_documents | PASS |
| original_218_chunks | PASS |
| original_extraction_clean | PASS |
| sdk_52_documents | PASS |
| sdk_218_chunks | PASS |
| sdk_extraction_clean | PASS |
| sdk_finalize_clean | PASS |
| indexes_ready | PASS |
| evidence_mapping | PASS |
| hard_negatives_separate | PASS |
| all_retrieval_rows | PASS |
| original_answer_scope | PASS |
| sdk_answer_scope | PASS |

## Gated retrieval by category

| Arm | Category | hit@5 | MRR | coverage@5 | Abstain | Mean ms | p50 ms | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| original_hybrid_fresh | single_hop | 1.00 | 0.97 | 1.00 | 0.00 | 1610.64 | 1607.80 | 1852.64 |
| original_hybrid_fresh | multi_hop | 0.84 | 0.76 | 0.65 | 0.00 | 2278.16 | 2318.21 | 2560.38 |
| original_hybrid_fresh | out_of_scope | 0.00 | 0.00 | 0.00 | 0.86 | 1408.63 | 1490.22 | 1564.31 |
| original_graph_fresh | single_hop | 1.00 | 0.97 | 1.00 | 0.00 | 2628.73 | 2620.31 | 3070.10 |
| original_graph_fresh | multi_hop | 0.88 | 0.77 | 0.68 | 0.00 | 3593.64 | 3715.14 | 4644.73 |
| original_graph_fresh | out_of_scope | 0.00 | 0.00 | 0.00 | 0.86 | 1727.88 | 1299.79 | 2461.72 |
| sdk_multipath | single_hop | 0.75 | 0.71 | 0.72 | 0.00 | 1929.65 | 1910.33 | 2253.26 |
| sdk_multipath | multi_hop | 0.76 | 0.59 | 0.44 | 0.00 | 2894.49 | 2766.60 | 3575.35 |
| sdk_multipath | out_of_scope | 0.00 | 0.00 | 0.00 | 0.86 | 1693.76 | 1771.36 | 1901.78 |
| sdk_passages | single_hop | 0.75 | 0.71 | 0.72 | 0.00 | 1813.78 | 1754.71 | 2159.82 |
| sdk_passages | multi_hop | 0.76 | 0.59 | 0.44 | 0.00 | 2853.60 | 2721.79 | 3502.03 |
| sdk_passages | out_of_scope | 0.00 | 0.00 | 0.00 | 0.86 | 1693.87 | 1712.73 | 2078.08 |

## Raw retrieval before the abstention gate

| Arm | Category | hit@5 | MRR | coverage@5 |
| --- | --- | ---: | ---: | ---: |
| original_hybrid_fresh | single_hop | 1.00 | 0.97 | 1.00 |
| original_hybrid_fresh | multi_hop | 0.84 | 0.76 | 0.65 |
| original_hybrid_fresh | out_of_scope | 0.00 | 0.00 | 0.00 |
| original_graph_fresh | single_hop | 1.00 | 0.97 | 1.00 |
| original_graph_fresh | multi_hop | 0.88 | 0.77 | 0.68 |
| original_graph_fresh | out_of_scope | 0.00 | 0.00 | 0.00 |
| sdk_multipath | single_hop | 0.75 | 0.71 | 0.72 |
| sdk_multipath | multi_hop | 0.76 | 0.59 | 0.44 |
| sdk_multipath | out_of_scope | 0.00 | 0.00 | 0.00 |
| sdk_passages | single_hop | 0.75 | 0.71 | 0.72 |
| sdk_passages | multi_hop | 0.76 | 0.59 | 0.44 |
| sdk_passages | out_of_scope | 0.00 | 0.00 | 0.00 |

## Multi-hop shared answers

| Arm | Answered | Fact accuracy | Conditional accuracy | Correct/answered | Fact recall | Inline citations | Expected citation hit | Mean answer ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| original_hybrid_fresh | 1.00 | 0.88 | 0.88 | 22/25 | 0.90 | 1 | 0.88 | 12427.88 |
| original_graph_fresh | 1.00 | 0.92 | 0.92 | 23/25 | 0.92 | 0.96 | 0.92 | 11659.61 |
| sdk_multipath | 1.00 | 0.72 | 0.72 | 18/25 | 0.77 | 0.96 | 0.80 | 26903.27 |
| sdk_passages | 1.00 | 0.64 | 0.64 | 16/25 | 0.74 | 0.96 | 0.80 | 12504.47 |

## Paired hit@5 counts

| Comparison | Both correct | Left only | Right only | Both wrong |
| --- | ---: | ---: | ---: | ---: |
| original_graph_fresh:vs:original_hybrid_fresh | 41 | 1 | 0 | 10 |
| sdk_multipath:vs:original_graph_fresh | 32 | 2 | 10 | 8 |
| sdk_multipath:vs:original_hybrid_fresh | 32 | 2 | 9 | 9 |
| sdk_multipath:vs:sdk_passages | 34 | 0 | 0 | 18 |

## Paired raw hit@5 counts before the gate

| Comparison | Both correct | Left only | Right only | Both wrong |
| --- | ---: | ---: | ---: | ---: |
| original_graph_fresh:vs:original_hybrid_fresh | 41 | 1 | 0 | 10 |
| sdk_multipath:vs:original_graph_fresh | 32 | 2 | 10 | 8 |
| sdk_multipath:vs:original_hybrid_fresh | 32 | 2 | 9 | 9 |
| sdk_multipath:vs:sdk_passages | 34 | 0 | 0 | 18 |

## Paired multi-hop answer-accuracy counts

| Comparison | Both correct | Left only | Right only | Both wrong |
| --- | ---: | ---: | ---: | ---: |
| original_graph_fresh:vs:original_hybrid_fresh | 22 | 1 | 0 | 2 |
| sdk_multipath:vs:original_graph_fresh | 18 | 0 | 5 | 2 |
| sdk_multipath:vs:original_hybrid_fresh | 17 | 1 | 5 | 2 |
| sdk_multipath:vs:sdk_passages | 16 | 2 | 0 | 7 |

## Abstention calibration

| Arm | Viable | Threshold | Answerable answered | OOS abstained |
| --- | --- | ---: | ---: | ---: |
| sdk_multipath | True | 0.050000 | 0/0 | 0/0 |
| sdk_passages | True | 0.050000 | 0/0 | 0/0 |

## Diagnostic ablations

| Arm | Category | hit@5 | MRR | coverage@5 | Fact accuracy | OOS refusal cand |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| original_graph_no_aliases | single_hop | 1.00 | 0.97 | 1.00 | n/a | n/a |
| original_graph_no_aliases | multi_hop | 0.88 | 0.79 | 0.69 | 0.92 | n/a |
| original_graph_no_aliases | out_of_scope | 0.00 | 0.00 | 0.00 | n/a | 0 |
| sdk_multipath_boosted | single_hop | 0.90 | 0.85 | 0.90 | n/a | n/a |
| sdk_multipath_boosted | multi_hop | 0.88 | 0.75 | 0.67 | 0.84 | n/a |
| sdk_multipath_boosted | out_of_scope | 0.00 | 0.00 | 0.00 | n/a | 0 |
| sdk_native_completion | multi_hop | n/a | n/a | n/a | 0.84 | n/a |
| sdk_native_completion | out_of_scope | n/a | n/a | n/a | n/a | 7 |

## Usage by role

| Role | Operations | Attempts | Prompt tokens | Completion tokens | Failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| extraction | 218 | 218 | 248086 | 72009 | 0 |
| query_keyword | 188 | 188 | 11884 | 1280 | 0 |
| dedup_judge | 0 | 0 | n/a | n/a | 0 |
| description_summary | 22 | 22 | 5486 | 2119 | 0 |
| native_completion | 32 | 32 | 97990 | 826 | 0 |
| original_ingestion | n/a | 218 | 70613 | 20353 | 0 |
| shared_answers | n/a | 0 | 128890 | 6338 | 0 |
