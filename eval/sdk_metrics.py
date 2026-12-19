"""Same-track metrics and report rendering for the controlled SDK matrix."""

from __future__ import annotations

from statistics import mean
from typing import Any

CATEGORIES = ("single_hop", "multi_hop", "out_of_scope")
ARMS = (
    "original_hybrid_fresh",
    "original_graph_fresh",
    "sdk_multipath",
    "sdk_passages",
)
COMPARISONS = (
    ("original_graph_fresh", "original_hybrid_fresh"),
    ("sdk_multipath", "original_graph_fresh"),
    ("sdk_multipath", "original_hybrid_fresh"),
    ("sdk_multipath", "sdk_passages"),
)


def _mean(rows, field):
    values = [row[field] for row in rows if row.get(field) is not None]
    return mean(values) if values else None


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    fraction = position - lower
    return values[lower] + fraction * (values[upper] - values[lower])


def summarize_retrieval(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result = {}
    for arm in ARMS:
        for category in CATEGORIES:
            cell = [row for row in rows if row["arm"] == arm and row["category"] == category]
            if not cell:
                continue
            latencies = [
                row.get("retrieval_latency_ms", row["latency_ms"]).get("total") for row in cell
            ]
            latencies = [value for value in latencies if value is not None]
            result[f"{arm}:{category}"] = {
                "count": len(cell),
                "hit": _mean(cell, "hit"),
                "mrr": _mean(cell, "mrr"),
                "coverage": _mean(cell, "coverage"),
                "raw_hit": _mean(cell, "raw_hit"),
                "raw_mrr": _mean(cell, "raw_mrr"),
                "raw_coverage": _mean(cell, "raw_coverage"),
                "abstain_rate": mean(float(row["abstained"]) for row in cell),
                "latency_mean_ms": mean(latencies) if latencies else None,
                "latency_p50_ms": _percentile(latencies, 0.50),
                "latency_p95_ms": _percentile(latencies, 0.95),
            }
    return result


def summarize_answers(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result = {}
    for arm in ARMS:
        cell = [
            row
            for row in rows
            if row["arm"] == arm
            and row["category"] == "multi_hop"
            and row["answer_status"] != "legacy_scope_excluded"
        ]
        answered = [row for row in cell if row["answer_status"] == "answered"]
        result[arm] = {
            "count": len(cell),
            "answered_rate": mean(float(row["answer_status"] == "answered") for row in cell),
            "fact_accuracy": _mean(cell, "fact_accuracy"),
            "fact_recall": _mean(cell, "fact_recall"),
            "conditional_fact_accuracy": _mean(answered, "fact_accuracy"),
            "correct_answers": sum(row["fact_accuracy"] == 1.0 for row in cell),
            "answered_count": len(answered),
            "inline_citation_rate": mean(bool(row["inline_citations"]) for row in cell),
            "expected_citation_hit": _mean(cell, "expected_citation_hit"),
            "answer_mean_ms": mean(row["latency_ms"].get("answer", 0.0) for row in cell),
        }
    return result


def paired_analysis(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    result = {}
    for left, right in COMPARISONS:
        counts = {"both_correct": 0, "left_only": 0, "right_only": 0, "both_wrong": 0}
        for question_id in sorted({row["question_id"] for row in rows}):
            left_row = next(
                (row for row in rows if row["arm"] == left and row["question_id"] == question_id),
                None,
            )
            right_row = next(
                (row for row in rows if row["arm"] == right and row["question_id"] == question_id),
                None,
            )
            if not left_row or not right_row:
                continue
            if field == "fact_accuracy" and left_row["category"] != "multi_hop":
                continue
            left_value = left_row.get(field)
            right_value = right_row.get(field)
            if left_value is None or right_value is None:
                continue
            left_correct = left_value == 1.0
            right_correct = right_value == 1.0
            key = (
                "both_correct"
                if left_correct and right_correct
                else (
                    "left_only" if left_correct else "right_only" if right_correct else "both_wrong"
                )
            )
            counts[key] += 1
        result[f"{left}:vs:{right}"] = counts
    return result


def _fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_markdown(report: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    retrieval = summarize_retrieval(rows)
    answers = summarize_answers(rows)
    hit_pairs = paired_analysis(rows, "hit")
    raw_hit_pairs = paired_analysis(rows, "raw_hit")
    answer_pairs = paired_analysis(rows, "fact_accuracy")
    lines = [
        f"# Controlled GraphRAG SDK comparison: {report['track']}",
        "",
        f"- Run status: **{report['status'].upper()}**",
        "- This is one model track, not a model leaderboard or a cross-track claim.",
        "- Publication review is still pending; no accuracy winner is asserted here.",
        f"- Model: {report['model']}",
        f"- Original graph: `{report['original_graph']}`",
        f"- SDK graph: `{report['sdk_graph']}`",
        "",
        "## Technical checks",
        "",
        "| Check | Result |",
        "| --- | --- |",
        *(
            f"| {name} | {'PASS' if passed else 'FAIL'} |"
            for name, passed in report["checks"].items()
        ),
        "",
        "## Gated retrieval by category",
        "",
        "| Arm | Category | hit@5 | MRR | coverage@5 | Abstain | Mean ms | p50 ms | p95 ms |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        for category in CATEGORIES:
            cell = retrieval[f"{arm}:{category}"]
            lines.append(
                f"| {arm} | {category} | {_fmt(cell['hit'])} | {_fmt(cell['mrr'])} | "
                f"{_fmt(cell['coverage'])} | {_fmt(cell['abstain_rate'])} | "
                f"{_fmt(cell['latency_mean_ms'])} | {_fmt(cell['latency_p50_ms'])} | "
                f"{_fmt(cell['latency_p95_ms'])} |"
            )
    lines += [
        "",
        "## Raw retrieval before the abstention gate",
        "",
        "| Arm | Category | hit@5 | MRR | coverage@5 |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        for category in CATEGORIES:
            cell = retrieval[f"{arm}:{category}"]
            lines.append(
                f"| {arm} | {category} | {_fmt(cell['raw_hit'])} | "
                f"{_fmt(cell['raw_mrr'])} | {_fmt(cell['raw_coverage'])} |"
            )
    lines += [
        "",
        "## Multi-hop shared answers",
        "",
        "| Arm | Answered | Fact accuracy | Conditional accuracy | Correct/answered | "
        "Fact recall | Inline citations | Expected citation hit | Mean answer ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        cell = answers[arm]
        lines.append(
            f"| {arm} | {_fmt(cell['answered_rate'])} | {_fmt(cell['fact_accuracy'])} | "
            f"{_fmt(cell['conditional_fact_accuracy'])} | "
            f"{cell['correct_answers']}/{cell['answered_count']} | "
            f"{_fmt(cell['fact_recall'])} | {_fmt(cell['inline_citation_rate'])} | "
            f"{_fmt(cell['expected_citation_hit'])} | {_fmt(cell['answer_mean_ms'])} |"
        )
    lines += [
        "",
        "## Paired hit@5 counts",
        "",
        "| Comparison | Both correct | Left only | Right only | Both wrong |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, counts in hit_pairs.items():
        lines.append(
            f"| {name} | {counts['both_correct']} | {counts['left_only']} | "
            f"{counts['right_only']} | {counts['both_wrong']} |"
        )
    lines += [
        "",
        "## Paired raw hit@5 counts before the gate",
        "",
        "| Comparison | Both correct | Left only | Right only | Both wrong |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, counts in raw_hit_pairs.items():
        lines.append(
            f"| {name} | {counts['both_correct']} | {counts['left_only']} | "
            f"{counts['right_only']} | {counts['both_wrong']} |"
        )
    lines += [
        "",
        "## Paired multi-hop answer-accuracy counts",
        "",
        "| Comparison | Both correct | Left only | Right only | Both wrong |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, counts in answer_pairs.items():
        lines.append(
            f"| {name} | {counts['both_correct']} | {counts['left_only']} | "
            f"{counts['right_only']} | {counts['both_wrong']} |"
        )
    lines += [
        "",
        "## Abstention calibration",
        "",
        "| Arm | Viable | Threshold | Answerable answered | OOS abstained |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for arm in ("sdk_multipath", "sdk_passages"):
        calibration = report.get("calibration", {}).get(arm)
        if not calibration or "selection" not in calibration:
            continue
        selection = calibration["selection"]
        answerable_total = selection.get("answerable_total", 6)
        out_of_scope_total = selection.get("out_of_scope_total", 6)
        lines.append(
            f"| {arm} | {selection['viable']} | {_fmt(selection['threshold'], 6)} | "
            f"{selection['answerable_answered']}/{answerable_total} | "
            f"{selection['out_of_scope_abstained']}/{out_of_scope_total} |"
        )
    if report.get("ablations"):
        lines += [
            "",
            "## Diagnostic ablations",
            "",
            "| Arm | Category | hit@5 | MRR | coverage@5 | Fact accuracy | OOS refusal cand |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for arm_name, payload in report["ablations"].items():
            for category, stats in payload.get("summary", {}).items():
                lines.append(
                    f"| {arm_name} | {category} | {_fmt(stats.get('hit'))} | "
                    f"{_fmt(stats.get('mrr'))} | {_fmt(stats.get('coverage'))} | "
                    f"{_fmt(stats.get('fact_accuracy'))} | "
                    f"{_fmt(stats.get('refusal_candidates'))} |"
                )
    lines += [
        "",
        "## Usage by role",
        "",
        "| Role | Operations | Attempts | Prompt tokens | Completion tokens | Failures |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for role, usage in report["usage_summary"].items():
        lines.append(
            f"| {role} | {_fmt(usage.get('operations', '—'))} | "
            f"{_fmt(usage.get('attempts', usage.get('extraction_attempts', '—')))} | "
            f"{_fmt(usage.get('prompt_tokens'))} | {_fmt(usage.get('completion_tokens'))} | "
            f"{_fmt(usage.get('failures', usage.get('extraction_failures', '—')))} |"
        )
    lines += [
        "",
        "## Review boundaries",
        "",
        "- Merge review is pending; merge counts are not merge-quality claims.",
        "- Changed-answer and citation review is pending; legacy fact metrics are "
        "string-presence proxies.",
        "- Native SDK completion, Text-to-Cypher, discovery, evolution, and incremental "
        "updates are outside this direct matrix.",
        "",
    ]
    return "\n".join(lines)
