# Controlled GraphRAG SDK comparison: local_qwen

- Run status: **COMPLETE**
- Model: mlx-community/Qwen3-14B-4bit
- Original graph: `ontology_original_local_qwen_20261215t171513z-602bee4f`
- SDK graph: `sdk_local_qwen_primary_20261215t171513z-602bee4f`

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
| all_retrieval_rows | PASS |
| original_answer_scope | PASS |
| sdk_answer_scope | PASS |

## Retrieval by category

| Arm | Category | hit@5 | MRR | coverage@5 | Abstain | Mean ms | p50 ms | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| original_hybrid_fresh | single_hop | 1.00 | 0.97 | 1.00 | 0.00 | 1663.11 | 1600.91 | 2501.87 |
| original_hybrid_fresh | multi_hop | 0.84 | 0.76 | 0.65 | 0.00 | 14082.49 | 14529.23 | 16643.15 |
| original_hybrid_fresh | out_of_scope | 0.00 | 0.00 | 0.00 | 0.86 | 1342.79 | 1418.67 | 1473.52 |
| original_graph_fresh | single_hop | 1.00 | 0.97 | 1.00 | 0.00 | 2624.37 | 2588.18 | 3051.20 |
| original_graph_fresh | multi_hop | 0.88 | 0.77 | 0.68 | 0.00 | 14141.93 | 13348.75 | 23919.68 |
| original_graph_fresh | out_of_scope | 0.00 | 0.00 | 0.00 | 0.86 | 1679.38 | 1303.58 | 2404.68 |
| sdk_multipath | single_hop | 0.75 | 0.63 | 0.75 | 0.20 | 1475.87 | 1460.78 | 1857.44 |
| sdk_multipath | multi_hop | 0.48 | 0.31 | 0.31 | 0.48 | 16073.52 | 21628.94 | 31803.30 |
| sdk_multipath | out_of_scope | 0.00 | 0.00 | 0.00 | 1.00 | 1383.79 | 1412.30 | 1601.11 |
| sdk_passages | single_hop | 0.75 | 0.63 | 0.75 | 0.20 | 1482.87 | 1482.63 | 1796.94 |
| sdk_passages | multi_hop | 0.48 | 0.31 | 0.31 | 0.48 | 8461.62 | 9558.37 | 16083.38 |
| sdk_passages | out_of_scope | 0.00 | 0.00 | 0.00 | 1.00 | 1291.46 | 1293.78 | 1520.83 |

## Multi-hop shared answers

| Arm | Answered | Fact accuracy | Fact recall | Inline citations | Expected citation hit | Mean answer ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| original_hybrid_fresh | 1.00 | 0.88 | 0.90 | 1 | 0.88 | 12301.79 |
| original_graph_fresh | 1.00 | 0.92 | 0.92 | 0.96 | 0.92 | 11600.31 |
| sdk_multipath | 0.52 | 0.48 | 0.48 | 0.52 | 0.48 | 13786.60 |
| sdk_passages | 0.52 | 0.48 | 0.48 | 0.52 | 0.48 | 6254.99 |

## Paired hit@5 counts

| Comparison | Both correct | Left only | Right only | Both wrong |
| --- | ---: | ---: | ---: | ---: |
| original_graph_fresh:vs:original_hybrid_fresh | 41 | 1 | 0 | 10 |
| sdk_multipath:vs:original_graph_fresh | 27 | 0 | 15 | 10 |
| sdk_multipath:vs:original_hybrid_fresh | 27 | 0 | 14 | 11 |
| sdk_multipath:vs:sdk_passages | 27 | 0 | 0 | 25 |

## Paired multi-hop answer-accuracy counts

| Comparison | Both correct | Left only | Right only | Both wrong |
| --- | ---: | ---: | ---: | ---: |
| original_graph_fresh:vs:original_hybrid_fresh | 22 | 1 | 0 | 2 |
| sdk_multipath:vs:original_graph_fresh | 12 | 0 | 11 | 2 |
| sdk_multipath:vs:original_hybrid_fresh | 12 | 0 | 10 | 3 |
| sdk_multipath:vs:sdk_passages | 12 | 0 | 0 | 13 |

## Abstention calibration

| Arm | Viable | Threshold | Answerable answered | OOS abstained |
| --- | --- | ---: | ---: | ---: |
| sdk_multipath | True | 0.743718 | 6/6 | 6/6 |
| sdk_passages | True | 0.743718 | 6/6 | 6/6 |

## Usage by role

| Role | Operations | Attempts | Prompt tokens | Completion tokens | Failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| extraction | 218 | 218 | 210647 | 95341 | 0 |
| query_keyword | 128 | 128 | 7978 | 852 | 0 |
| dedup_judge | 36 | 36 | 102986 | 4513 | 0 |
| description_summary | 30 | 30 | 9052 | 3194 | 0 |
| original_ingestion | n/a | 218 | 70613 | 20353 | 0 |
| shared_answers | n/a | 0 | 64355 | 3660 | 0 |
