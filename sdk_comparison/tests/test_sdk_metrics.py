from eval.run_sdk_eval import changed_answer_cases
from eval.sdk_metrics import (
    paired_analysis,
    render_markdown,
    summarize_answers,
    summarize_retrieval,
)

ARMS = (
    "original_hybrid_fresh",
    "original_graph_fresh",
    "sdk_multipath",
    "sdk_passages",
)
CATEGORIES = ("single_hop", "multi_hop", "out_of_scope")


def row(arm, category, *, hit=1.0, accuracy=1.0):
    return {
        "arm": arm,
        "question_id": category,
        "category": category,
        "hit": hit,
        "mrr": hit,
        "coverage": hit,
        "abstained": False,
        "latency_ms": {"total": 10.0, "answer": 5.0},
        "answer_status": "answered",
        "fact_accuracy": accuracy if category == "multi_hop" else None,
        "fact_recall": accuracy if category == "multi_hop" else None,
        "inline_citations": ["corpus/a.md#0"],
        "expected_citation_hit": True,
    }


def sample_rows():
    return [row(arm, category) for arm in ARMS for category in CATEGORIES]


def test_retrieval_and_answer_summaries():
    rows = sample_rows()
    retrieval = summarize_retrieval(rows)
    assert retrieval["sdk_multipath:multi_hop"]["hit"] == 1.0
    assert retrieval["sdk_multipath:multi_hop"]["latency_p95_ms"] == 10.0
    answers = summarize_answers(rows)
    assert answers["sdk_multipath"]["fact_accuracy"] == 1.0
    assert answers["sdk_multipath"]["answered_rate"] == 1.0


def test_paired_analysis_stays_within_named_arms():
    rows = sample_rows()
    for current in rows:
        if current["arm"] == "original_graph_fresh" and current["category"] == "multi_hop":
            current["hit"] = 0.0
            current["fact_accuracy"] = 0.0
    pairs = paired_analysis(rows, "hit")
    assert pairs["original_graph_fresh:vs:original_hybrid_fresh"]["right_only"] == 1
    answers = paired_analysis(rows, "fact_accuracy")
    assert answers["original_graph_fresh:vs:original_hybrid_fresh"]["right_only"] == 1


def test_markdown_report_has_no_cross_track_claim():
    report = {
        "track": "local_qwen",
        "status": "complete",
        "model": "test-model",
        "original_graph": "original",
        "sdk_graph": "sdk",
        "checks": {"rows": True},
        "calibration": {
            arm: {
                "selection": {
                    "viable": True,
                    "threshold": 0.5,
                    "answerable_answered": 6,
                    "out_of_scope_abstained": 6,
                }
            }
            for arm in ("sdk_multipath", "sdk_passages")
        },
        "usage_summary": {
            "extraction": {
                "operations": 1,
                "attempts": 1,
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "failures": 0,
            }
        },
    }
    markdown = render_markdown(report, sample_rows())
    assert "local_qwen" in markdown
    assert "not a model leaderboard" in markdown
    assert "Merge review is pending" in markdown


def test_changed_answer_cases_use_named_arm_order():
    rows = [
        {
            "question_id": "mh-01",
            "arm": "original_graph_fresh",
            "category": "multi_hop",
            "fact_accuracy": 1.0,
        },
        {
            "question_id": "mh-01",
            "arm": "sdk_multipath",
            "category": "multi_hop",
            "fact_accuracy": 0.0,
        },
    ]
    case = changed_answer_cases(rows)[0]
    assert case["left_arm"] == "sdk_multipath"
    assert case["right_arm"] == "original_graph_fresh"
    assert case["left_fact_accuracy"] == 0.0
    assert case["right_fact_accuracy"] == 1.0
