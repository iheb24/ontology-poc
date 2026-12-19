from ontology.config import Settings
from ontology.sdk_comparison.model_tracks import QWEN_MODEL, ModelTrack, Role
from ontology.sdk_comparison.spike import _health, _merge_health, build_spike_providers


def test_qwen_factory_overrides_unrelated_model_setting(monkeypatch):
    monkeypatch.setattr("ontology.sdk_comparison.spike.FastEmbedSDKAdapter", lambda: object())
    settings = Settings(_env_file=None, llm_model="mlx-community/Qwen3-8B-4bit")
    providers = build_spike_providers(settings, ModelTrack.LOCAL_QWEN)
    assert providers.original._model == QWEN_MODEL
    assert providers.extraction.model_name == QWEN_MODEL
    assert providers.summary.role is Role.DESCRIPTION_SUMMARY
    assert len(providers.llms) == 4


def healthy_report():
    ingestion_result = {
        "chunks_indexed": 4,
        "metadata": {
            "extraction": {
                "failed_chunks": [],
                "relation_failed_chunks": [],
                "chunks_skipped": 0,
            }
        },
    }
    return {
        "original_extraction": {"status": "passed"},
        "ingestion": {
            "results": [dict(ingestion_result) for _ in range(3)],
            "errors": [],
            "finalize": {
                "dedup_pending": 0,
                "dedup_unresolved": [],
                "description_summary_failures": [],
                "judge_stats": {"llm_failed": 0},
                "indexes": {name: True for name in range(6)},
            },
        },
        "evidence_map": {"status": "validated"},
        "merge_health": {"status": "checked", "hard_negative_flags": []},
        "queries": [
            {"question_id": "sh-03", "mapped_chunks": [{"label": "a#0"}]},
            {"question_id": "mh-08", "mapped_chunks": [{"label": "b#1"}]},
            {"question_id": "oos-01", "mapped_chunks": []},
        ],
    }


def healthy_usage():
    return {
        "extraction": {"operations": 3, "usage_missing": 0},
        "query_keyword": {"operations": 3, "usage_missing": 0, "failures": 0},
    }


def test_healthy_spike_is_go():
    assert all(_health(healthy_report(), healthy_usage()).values())


def test_failed_extraction_is_not_empty_success():
    report = healthy_report()
    report["ingestion"]["results"][0]["metadata"]["extraction"]["failed_chunks"] = ["chunk-1"]
    checks = _health(report, healthy_usage())
    assert not checks["no_extraction_or_write_failures"]
    assert not all(checks.values())


def test_empty_query_list_does_not_pass_retrieval():
    report = healthy_report()
    report["queries"] = []
    assert not _health(report, healthy_usage())["retrieval"]


def test_mapping_and_usage_failures_are_visible():
    report = healthy_report()
    report["evidence_map"]["status"] = "failed"
    usage = healthy_usage()
    usage["query_keyword"]["failures"] = 1
    checks = _health(report, usage)
    assert not checks["evidence_mapping"]
    assert not checks["query_provider_calls_clean"]


def test_hard_negative_merge_makes_spike_unhealthy():
    report = healthy_report()
    report["merge_health"] = _merge_health(
        [["fraud_scorer__service", ["Service"], "Fraud", ["Fraud Scorer"]]]
    )
    assert len(report["merge_health"]["hard_negative_flags"]) == 1
    assert not _health(report, healthy_usage())["hard_negatives_separate"]


def test_hard_negative_entities_can_remain_separate():
    report = healthy_report()
    report["merge_health"] = _merge_health(
        [
            ["fraud__service", ["Service"], "Fraud", []],
            ["fraud_scorer__component", ["Component"], "Fraud Scorer", []],
        ]
    )
    assert _health(report, healthy_usage())["hard_negatives_separate"] is True
