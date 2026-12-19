from eval.review_sdk_eval import enrich_rows
from eval.sdk_metrics import summarize_retrieval


def test_review_derivation_separates_raw_metrics_and_answer_latency():
    row = {
        "arm": "sdk_multipath",
        "category": "multi_hop",
        "expected_ids": ["expected"],
        "retrieved": [{"original_id": "expected"}],
        "hit": 0.0,
        "mrr": 0.0,
        "coverage": 0.0,
        "abstained": True,
        "latency_ms": {"total": 12.0, "answer": 5.0},
    }
    enriched = enrich_rows([row])
    assert enriched[0]["raw_hit"] == 1.0
    assert enriched[0]["raw_mrr"] == 1.0
    assert enriched[0]["raw_coverage"] == 1.0
    assert enriched[0]["retrieval_latency_ms"]["total"] == 7.0
    summary = summarize_retrieval(enriched)["sdk_multipath:multi_hop"]
    assert summary["raw_hit"] == 1.0
    assert summary["hit"] == 0.0
    assert summary["latency_mean_ms"] == 7.0
