from pathlib import Path

from eval.run_eval import GoldenQuestion, load_dataset
from ontology.sdk_comparison.answers import (
    EvidenceGate,
    choose_threshold,
    load_calibration,
    validate_calibration_questions,
)

ROOT = Path(__file__).resolve().parents[2]


def calibration_row(category, score):
    return {
        "question": GoldenQuestion(id=f"{category}-{score}", query="q", category=category),
        "scores": [score],
        "top_score": score,
    }


def test_calibration_file_is_valid_and_disjoint_from_golden_oos():
    questions, digest = load_calibration(ROOT / "eval/sdk_calibration.jsonl")
    validate_calibration_questions(questions)
    assert len(digest) == 64
    golden_oos = {
        question.query for question in load_dataset() if question.category == "out_of_scope"
    }
    assert not golden_oos & {
        question.query for question in questions if question.category == "out_of_scope"
    }
    assert all(
        question.expected_chunks and question.expected_answers
        for question in questions
        if question.category != "out_of_scope"
    )


def test_threshold_is_selected_only_on_calibration_rows():
    rows = [
        *[calibration_row("single_hop", 0.8 + index / 100) for index in range(6)],
        *[calibration_row("out_of_scope", 0.1 + index / 100) for index in range(6)],
    ]
    selected = choose_threshold(rows)
    assert selected["viable"] is True
    assert selected["answerable_answered"] == 6
    assert selected["out_of_scope_abstained"] == 6
    assert 0.15 < selected["threshold"] < 0.8
    gate = EvidenceGate(viable=True, threshold=selected["threshold"])
    assert not gate.decide([0.8]).abstained
    assert gate.decide([0.1]).abstained


def test_no_viable_gate_when_answerable_coverage_would_be_zero():
    rows = [
        *[calibration_row("single_hop", 0.1 + index / 100) for index in range(6)],
        *[calibration_row("out_of_scope", 0.9 + index / 100) for index in range(6)],
    ]
    selected = choose_threshold(rows)
    assert selected["viable"] is False
    gate = EvidenceGate(viable=False, threshold=None)
    decision = gate.decide([0.1])
    assert decision.reason == "not_viable"
    assert decision.abstained is False
    assert gate.decide([]).top_score is None


def test_threshold_uses_actual_oos_count_and_category_coverage():
    rows = [
        *[calibration_row("single_hop", 0.8 + index / 100) for index in range(6)],
        *[calibration_row("multi_hop", 0.7 + index / 100) for index in range(6)],
        *[calibration_row("out_of_scope", 0.1 + index / 100) for index in range(12)],
    ]
    selected = choose_threshold(rows)
    assert selected["viable"] is True
    assert selected["out_of_scope_total"] == 12
    assert selected["out_of_scope_abstained"] == 12
    assert selected["answered_by_category"] == {"single_hop": 6, "multi_hop": 6}


def test_category_with_too_few_answers_cannot_produce_a_gate():
    rows = [
        *[calibration_row("single_hop", 0.9) for _ in range(6)],
        *[calibration_row("multi_hop", 0.05) for _ in range(6)],
        *[calibration_row("out_of_scope", 0.1) for _ in range(12)],
    ]
    assert choose_threshold(rows)["viable"] is False


def test_calibration_v2_has_multi_hop_and_disjoint_oos():
    questions, _ = load_calibration(ROOT / "eval/sdk_calibration_v2.jsonl")
    validate_calibration_questions(
        questions,
        expected_answerable=12,
        expected_unanswerable=12,
    )
    assert sum(question.category == "single_hop" for question in questions) == 6
    assert sum(question.category == "multi_hop" for question in questions) == 6
    golden_oos = {
        question.query for question in load_dataset() if question.category == "out_of_scope"
    }
    assert not golden_oos & {
        question.query for question in questions if question.category == "out_of_scope"
    }
