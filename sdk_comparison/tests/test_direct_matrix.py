import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from ontology.adapters.llm import LLMStats
from ontology.sdk_comparison.direct import (
    ALL_ARMS,
    ORIGINAL_ARMS,
    SDK_ARMS,
    AuditingJudge,
    DirectMatrix,
    PassageRouter,
    usage_delta,
)


def test_passage_router_is_chunk_only():
    router = PassageRouter()
    assert asyncio.run(router.plan("question")) == {"chunks"}


def test_auditing_judge_preserves_verdicts_and_usage():
    inner = Mock()
    inner.judge = AsyncMock(return_value=[])
    inner.usage.return_value = {"llm_calls": 0}
    judge = AuditingJudge(inner)
    assert asyncio.run(judge.judge([], retry=True)) == []
    assert judge.events[0]["retry"] is True
    assert judge.usage() == {"llm_calls": 0}


def test_usage_delta_does_not_invent_missing_tokens():
    before = {"operations": 1, "prompt_tokens": None, "failures": 0}
    after = {"operations": 3, "prompt_tokens": None, "failures": 1}
    assert usage_delta(before, after) == {
        "operations": 2,
        "prompt_tokens": 0,
        "failures": 1,
    }


def complete_rows():
    rows = []
    for arm in ALL_ARMS:
        for category, count in (("single_hop", 20), ("multi_hop", 25), ("out_of_scope", 7)):
            for index in range(count):
                rows.append(
                    {
                        "arm": arm.value,
                        "question_id": f"{category}-{index}",
                        "category": category,
                        "answer_status": (
                            "legacy_scope_excluded"
                            if category == "single_hop"
                            else "answered" if category == "multi_hop" else "gate_only"
                        ),
                        "error": None,
                    }
                )
    return rows


def healthy_matrix(tmp_path):
    matrix = DirectMatrix.__new__(DirectMatrix)
    matrix.report_dir = tmp_path
    matrix.sdk_llms = {}
    matrix.original_llm = Mock(stats=LLMStats())
    matrix.shared_answer_llm = Mock(stats=LLMStats())
    matrix.evidence = SimpleNamespace(by_sdk_id={str(index): None for index in range(218)})
    matrix.rows = complete_rows()
    matrix.report = {
        "original_ingestion": {"result": {"files": 52, "chunks": 218, "extraction_failures": 0}},
        "sdk_ingestion": {
            "results": [
                {
                    "chunks_indexed": 4 if index < 50 else 9,
                    "metadata": {"extraction": {}},
                }
                for index in range(52)
            ],
            "errors": [],
            "finalize": {
                "dedup_pending": 0,
                "dedup_unresolved": [],
                "description_summary_failures": [],
                "judge_stats": {"llm_failed": 0},
                "indexes": {str(index): True for index in range(6)},
            },
        },
        "merge_audit": {"hard_negative_flags": []},
        "errors": [],
    }
    return matrix


def test_finish_accepts_all_answer_and_abstention_outcomes(tmp_path):
    matrix = healthy_matrix(tmp_path)
    for row in matrix.rows:
        if row["arm"] in ORIGINAL_ARMS and row["category"] == "multi_hop":
            row["answer_status"] = "abstained"
    report = matrix.finish()
    assert report["status"] == "complete"
    assert report["checks"]["original_answer_scope"] is True
    assert report["checks"]["sdk_answer_scope"] is True
    assert report["question_counts"]["retrieval_rows"] == 208
    assert report["question_counts"]["answered_rows"] == 50
    assert report["question_counts"]["abstained_answer_rows"] == 50
    assert report["question_counts"]["gate_only_rows"] == 28
    assert report["question_counts"]["legacy_scope_excluded"] == 80


def test_finish_rejects_missing_rows(tmp_path):
    matrix = healthy_matrix(tmp_path)
    matrix.rows.pop()
    report = matrix.finish()
    assert report["status"] == "incomplete"
    assert report["checks"]["all_retrieval_rows"] is False


def test_arm_sets_stay_separate():
    assert set(ORIGINAL_ARMS).isdisjoint(SDK_ARMS)
    assert len(ALL_ARMS) == 4
