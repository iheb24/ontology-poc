"""Unit tests for the eval harness: metric math, dataset integrity, verdict."""

import uuid
from collections import Counter

from eval.run_eval import (
    GoldenQuestion,
    aggregate,
    answer_fact_metrics,
    coverage_at_k,
    hit_at_k,
    load_dataset,
    reciprocal_rank,
    render_report,
    verdict,
)
from ontology.adapters.llm import LLMStats
from ontology.config import Settings
from ontology.ingest.chunker import chunk_markdown


class TestMetrics:
    def test_hit_at_k(self):
        retrieved = ["a", "b", "c"]
        assert hit_at_k(retrieved, {"b"}, k=2) == 1.0
        assert hit_at_k(retrieved, {"c"}, k=2) == 0.0
        assert hit_at_k(retrieved, set()) == 0.0

    def test_reciprocal_rank(self):
        assert reciprocal_rank(["a", "b", "c"], {"c"}) == 1.0 / 3
        assert reciprocal_rank(["a"], {"zzz"}) == 0.0

    def test_coverage_at_k(self):
        retrieved = ["a", "b", "c", "d"]
        assert coverage_at_k(retrieved, {"a", "b", "d"}, k=2) == 2 / 3
        assert coverage_at_k(retrieved, set()) == 0.0


class TestDataset:
    def test_dataset_shape_matches_the_plan(self):
        dataset = load_dataset()
        counts = Counter(question.category for question in dataset)
        assert counts["single_hop"] == 20
        assert counts["multi_hop"] == 25
        assert counts["out_of_scope"] == 7
        assert len(dataset) == 52
        for question in dataset:
            if question.category == "multi_hop":
                assert question.expected_answers, question.id

    def test_out_of_scope_questions_expect_no_evidence(self):
        dataset = load_dataset()
        for question in dataset:
            if question.category == "out_of_scope":
                assert question.expected_chunks == []

    def test_expected_chunks_resolve_to_uuid5_ids(self):
        dataset = load_dataset()
        question = next(q for q in dataset if q.id == "sh-03")
        assert question.expected_ids == {
            str(uuid.uuid5(uuid.NAMESPACE_URL, "corpus/adr-001-session-cache.md#2"))
        }

    def test_expected_chunks_point_at_real_corpus_files(self):
        from pathlib import Path

        corpus = Path(__file__).resolve().parent.parent / "corpus"
        for question in load_dataset():
            for label in question.expected_chunks:
                source, index = label.rsplit("#", 1)
                doc_path = corpus.parent / source
                assert doc_path.is_file(), label
                assert index.isdigit(), label
                chunks = chunk_markdown(doc_path.read_text(encoding="utf-8"), source)
                assert int(index) < len(chunks), f"{label} out of range ({len(chunks)} chunks)"


class TestVerdict:
    def make_agg(self, mh_hybrid, mh_graph, sh_hybrid, sh_graph, oos_graph_abstain):
        def cell(hit, mrr, coverage, abstain=0.0):
            return {"hit": hit, "mrr": mrr, "coverage": coverage, "abstain_rate": abstain}

        return {
            "multi_hop": {"hybrid": cell(*mh_hybrid), "ontology_graph": cell(*mh_graph)},
            "single_hop": {"hybrid": cell(*sh_hybrid), "ontology_graph": cell(*sh_graph)},
            "out_of_scope": {
                "hybrid": cell(0, 0, 0),
                "ontology_graph": cell(0, 0, 0, abstain=oos_graph_abstain),
            },
        }

    def test_pass_when_graph_wins_multi_hop(self):
        agg = self.make_agg((0.5, 0.4, 0.3), (0.8, 0.7, 0.6), (0.9, 0.9, 0.9), (0.9, 0.9, 0.9), 1.0)
        passed, _ = verdict(agg)
        assert passed

    def test_fail_when_graph_does_not_beat_hybrid(self):
        agg = self.make_agg((0.8, 0.7, 0.6), (0.5, 0.4, 0.3), (0.9, 0.9, 0.9), (0.9, 0.9, 0.9), 1.0)
        passed, _ = verdict(agg)
        assert not passed

    def test_fail_on_single_hop_regression(self):
        agg = self.make_agg((0.5, 0.4, 0.3), (0.8, 0.7, 0.6), (0.9, 0.9, 0.9), (0.7, 0.6, 0.9), 1.0)
        passed, _ = verdict(agg)
        assert not passed

    def test_fail_when_not_abstaining(self):
        agg = self.make_agg((0.5, 0.4, 0.3), (0.8, 0.7, 0.6), (0.9, 0.9, 0.9), (0.9, 0.9, 0.9), 0.4)
        passed, lines = verdict(agg)
        assert not passed
        assert any("abstention" in line for line in lines)


class TestAggregate:
    def test_means_per_category_and_mode(self):
        rows = [
            {
                "id": "x",
                "query": "q",
                "category": "single_hop",
                "mode": "hybrid",
                "hit": 1.0,
                "mrr": 1.0,
                "coverage": 0.5,
                "abstained": False,
                "latency_ms": {"total": 10.0},
            },
            {
                "id": "y",
                "query": "q",
                "category": "single_hop",
                "mode": "hybrid",
                "hit": 0.0,
                "mrr": 0.0,
                "coverage": 0.0,
                "abstained": True,
                "latency_ms": {"total": 20.0},
            },
        ]
        cell = aggregate(rows)["single_hop"]["hybrid"]
        assert cell["hit"] == 0.5
        assert cell["abstain_rate"] == 0.5


class TestRenderReport:
    def test_includes_mrr_columns_and_optional_chat_section(self):
        dataset = [
            GoldenQuestion(id="sh-1", query="q1", category="single_hop", expected_chunks=["a#0"]),
            GoldenQuestion(id="mh-1", query="q2", category="multi_hop", expected_chunks=["b#0"]),
            GoldenQuestion(id="oos-1", query="q3", category="out_of_scope"),
        ]
        rows = [
            {
                "id": "sh-1",
                "query": "q1",
                "category": "single_hop",
                "mode": "hybrid",
                "hit": 1.0,
                "mrr": 1.0,
                "coverage": 1.0,
                "abstained": False,
                "latency_ms": {"total": 10.0},
            },
            {
                "id": "sh-1",
                "query": "q1",
                "category": "single_hop",
                "mode": "ontology_graph",
                "hit": 1.0,
                "mrr": 1.0,
                "coverage": 1.0,
                "abstained": False,
                "latency_ms": {"total": 11.0},
            },
            {
                "id": "mh-1",
                "query": "q2",
                "category": "multi_hop",
                "mode": "hybrid",
                "hit": 1.0,
                "mrr": 0.5,
                "coverage": 1.0,
                "abstained": False,
                "latency_ms": {"total": 10.0},
            },
            {
                "id": "mh-1",
                "query": "q2",
                "category": "multi_hop",
                "mode": "ontology_graph",
                "hit": 1.0,
                "mrr": 1.0,
                "coverage": 1.0,
                "abstained": False,
                "latency_ms": {"total": 12.0},
            },
            {
                "id": "oos-1",
                "query": "q3",
                "category": "out_of_scope",
                "mode": "hybrid",
                "hit": 0.0,
                "mrr": 0.0,
                "coverage": 0.0,
                "abstained": True,
                "latency_ms": {"total": 8.0},
            },
            {
                "id": "oos-1",
                "query": "q3",
                "category": "out_of_scope",
                "mode": "ontology_graph",
                "hit": 0.0,
                "mrr": 0.0,
                "coverage": 0.0,
                "abstained": True,
                "latency_ms": {"total": 9.0},
            },
        ]
        agg = aggregate(rows)
        passed, verdict_lines = verdict(agg)
        chat_rows = [
            {
                "id": "mh-1",
                "mode": "hybrid",
                "abstained": False,
                "has_inline_citation": False,
                "expected_citation_hit": False,
                "fact_recall": 0.5,
                "fact_accuracy": 0.0,
                "answer_ms": 100.0,
            },
            {
                "id": "mh-1",
                "mode": "ontology_graph",
                "abstained": False,
                "has_inline_citation": True,
                "expected_citation_hit": True,
                "fact_recall": 1.0,
                "fact_accuracy": 1.0,
                "answer_ms": 120.0,
            },
        ]
        report = render_report(
            Settings(_env_file=None),
            dataset,
            rows,
            agg,
            verdict_lines,
            passed,
            None,
            LLMStats(),
            chat_rows=chat_rows,
        )
        assert "| Question | hit@5 hybrid | hit@5 graph | MRR hybrid | MRR graph" in report
        assert "| mh-1 | 1 | 1 | 0.50 | 1.00 | 1.00 | 1.00 |" in report
        assert "## Multi-hop chat (end-to-end)" in report
        assert "| ontology_graph | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 120.00 |" in report
        assert "## Multi-hop chat detail" in report
        assert "| mh-1 | 0 | 1 | 0.50 | 1.00 | 0 | 1 |" in report


class TestAnswerFactMetrics:
    def test_word_boundary_case_insensitive_matching(self):
        recall, acc = answer_fact_metrics(
            "Checkout is owned by the payments team [doc#0].",
            ["Checkout", "Payments"],
            abstained=False,
        )
        assert recall == 1.0 and acc == 1.0

    def test_partial_or_abstained_answers(self):
        recall, acc = answer_fact_metrics("Checkout failed.", ["Checkout", "Payments"], False)
        assert recall == 0.5 and acc == 0.0
        assert answer_fact_metrics("Checkout Payments", ["Checkout"], abstained=True) == (0.0, 0.0)
