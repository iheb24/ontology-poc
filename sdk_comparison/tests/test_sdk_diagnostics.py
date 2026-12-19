from ontology.sdk_comparison.model_tracks import PrimaryArm
from eval.run_sdk_diagnostics import paired_gate_comparison, refusal_candidate


def test_prompt_refusal_is_only_a_review_candidate():
    assert refusal_candidate("I don't have enough information in the context.")
    assert refusal_candidate("The context has insufficient evidence.")
    assert refusal_candidate("The provided evidence does not contain the answer.")
    assert refusal_candidate("The context does not provide this information.")
    assert not refusal_candidate("Checkout is owned by Payments [corpus/service-checkout.md#0].")


def test_gate_comparison_counts_recovered_and_regressed_answers():
    primary = [
        {
            "arm": PrimaryArm.SDK_MULTIPATH.value,
            "question_id": "mh-01",
            "category": "multi_hop",
            "fact_accuracy": 0.0,
        },
        {
            "arm": PrimaryArm.SDK_MULTIPATH.value,
            "question_id": "mh-02",
            "category": "multi_hop",
            "fact_accuracy": 1.0,
        },
    ]
    diagnostic = [
        {
            "arm": PrimaryArm.SDK_MULTIPATH.value,
            "question_id": "mh-01",
            "category": "multi_hop",
            "answerer": "ungated_shared",
            "fact_accuracy": 1.0,
        },
        {
            "arm": PrimaryArm.SDK_MULTIPATH.value,
            "question_id": "mh-02",
            "category": "multi_hop",
            "answerer": "ungated_shared",
            "fact_accuracy": 0.0,
        },
    ]
    result = paired_gate_comparison(primary, diagnostic)
    assert result["recovered_correct_after_ungating"] == 1
    assert result["regressed_after_ungating"] == 1
