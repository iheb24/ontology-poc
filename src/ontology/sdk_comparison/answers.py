"""Single-pass SDK evidence scoring and pre-golden abstention calibration."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from eval.run_eval import GoldenQuestion
from ontology.sdk_comparison.chunking import ControlledChunk
from ontology.sdk_comparison.providers import FastEmbedSDKAdapter


def _cosine(left: list[float], right: list[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return numerator / (left_norm * right_norm)


def score_evidence(
    query: str,
    records: list[ControlledChunk],
    embedder: FastEmbedSDKAdapter,
) -> list[float]:
    if not records:
        return []
    query_vector = embedder.embed_query(query)
    document_vectors = embedder.embed_documents([record.prefixed_text for record in records])
    return [_cosine(query_vector, vector) for vector in document_vectors]


@dataclass(frozen=True)
class GateDecision:
    viable: bool
    threshold: float | None
    top_score: float | None
    abstained: bool
    reason: str


class EvidenceGate:
    def __init__(self, *, viable: bool, threshold: float | None) -> None:
        self.viable = viable
        self.threshold = threshold

    def decide(self, scores: list[float]) -> GateDecision:
        top_score = max(scores) if scores else None
        if not self.viable or self.threshold is None:
            return GateDecision(
                viable=False,
                threshold=None,
                top_score=top_score,
                abstained=False,
                reason="not_viable",
            )
        abstained = top_score is None or top_score < self.threshold
        return GateDecision(
            viable=True,
            threshold=self.threshold,
            top_score=top_score,
            abstained=abstained,
            reason="below_threshold" if abstained else "above_threshold",
        )


def load_calibration(path: Path) -> tuple[list[GoldenQuestion], str]:
    raw = path.read_bytes()
    questions = [GoldenQuestion(**json.loads(line)) for line in raw.decode().splitlines() if line]
    return questions, hashlib.sha256(raw).hexdigest()


def choose_threshold(
    rows: list[dict[str, Any]], min_answerable_fraction: float = 0.5
) -> dict[str, Any]:
    answerable_totals = {}
    for row in rows:
        category = row["question"].category
        if category != "out_of_scope":
            answerable_totals[category] = answerable_totals.get(category, 0) + 1
    out_of_scope_total = sum(row["question"].category == "out_of_scope" for row in rows)
    scores = sorted({row["top_score"] for row in rows if row["top_score"] is not None})
    candidates = {score - 1e-9 for score in scores}
    candidates.update((left + right) / 2 for left, right in zip(scores, scores[1:]))
    candidates.add(scores[-1] + 1e-9 if scores else 0.0)
    best = None
    for threshold in sorted(candidates):
        gate = EvidenceGate(viable=True, threshold=threshold)
        decisions = [gate.decide(row["scores"]) for row in rows]
        oos_abstentions = sum(
            decision.abstained
            for row, decision in zip(rows, decisions, strict=True)
            if row["question"].category == "out_of_scope"
        )
        if oos_abstentions != out_of_scope_total:
            continue
        answered_by_category = {}
        for category in answerable_totals:
            answered_by_category[category] = sum(
                not decision.abstained
                for row, decision in zip(rows, decisions, strict=True)
                if row["question"].category == category
            )
        if any(
            answered_by_category[category] < math.ceil(total * min_answerable_fraction)
            for category, total in answerable_totals.items()
        ):
            continue
        answered = sum(answered_by_category.values())
        margins = [
            abs(row["top_score"] - threshold) for row in rows if row["top_score"] is not None
        ]
        margin = min(margins, default=1.0)
        candidate = {
            "viable": True,
            "threshold": threshold,
            "answerable_answered": answered,
            "answerable_total": sum(answerable_totals.values()),
            "answered_by_category": answered_by_category,
            "out_of_scope_abstained": oos_abstentions,
            "out_of_scope_total": out_of_scope_total,
            "min_answerable_fraction": min_answerable_fraction,
            "margin": margin,
        }
        if best is None or (answered, margin) > (best["answerable_answered"], best["margin"]):
            best = candidate
    return best or {
        "viable": False,
        "threshold": None,
        "answerable_answered": 0,
        "answerable_total": sum(answerable_totals.values()),
        "answered_by_category": {},
        "out_of_scope_abstained": 0,
        "out_of_scope_total": out_of_scope_total,
        "min_answerable_fraction": min_answerable_fraction,
        "margin": None,
    }


def calibration_row(
    question: GoldenQuestion,
    records: list[ControlledChunk],
    scores: list[float],
) -> dict[str, Any]:
    return {
        "question": question,
        "question_id": question.id,
        "category": question.category,
        "labels": [record.label for record in records],
        "scores": scores,
        "top_score": max(scores) if scores else None,
    }


def gate_from_calibration(rows: list[dict[str, Any]]) -> tuple[EvidenceGate, dict[str, Any]]:
    selected = choose_threshold(rows)
    gate = EvidenceGate(viable=selected["viable"], threshold=selected["threshold"])
    decisions = [gate.decide(row["scores"]) for row in rows]
    details = [
        {
            "question_id": row["question_id"],
            "category": row["category"],
            "labels": row["labels"],
            "top_score": row["top_score"],
            "abstained": decision.abstained,
            "reason": decision.reason,
        }
        for row, decision in zip(rows, decisions, strict=True)
    ]
    return gate, {"selection": selected, "questions": details}


def validate_calibration_questions(
    questions: Iterable[GoldenQuestion],
    *,
    expected_answerable: int = 6,
    expected_unanswerable: int = 6,
) -> None:
    questions = list(questions)
    answerable = [question for question in questions if question.category != "out_of_scope"]
    unanswerable = [question for question in questions if question.category == "out_of_scope"]
    if (
        len(questions) != expected_answerable + expected_unanswerable
        or len(answerable) != expected_answerable
        or len(unanswerable) != expected_unanswerable
    ):
        raise ValueError("calibration question counts do not match the declared configuration")
    if any(
        not question.expected_chunks or not question.expected_answers for question in answerable
    ):
        raise ValueError("every answerable calibration question needs evidence and answers")
    if any(question.expected_chunks for question in unanswerable):
        raise ValueError("unanswerable calibration questions must not expect evidence")


_REFUSAL_PATTERNS = (
    "don't have enough",
    "not enough information",
    "insufficient",
    "cannot answer",
    "can't answer",
    "not provided",
    "not mentioned",
    "not available",
    "no information",
    "not in the context",
    "does not contain",
    "do not contain",
    "does not provide",
    "do not provide",
    "does not specify",
    "not in the provided",
)


def refusal_candidate(answer: str) -> bool:
    text = (answer or "").lower()
    return any(pattern in text for pattern in _REFUSAL_PATTERNS)
