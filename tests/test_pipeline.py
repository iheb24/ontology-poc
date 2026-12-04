"""Unit tests for the ingestion pipeline (stores, embedder and LLM mocked)."""

from unittest.mock import Mock

from ontology.adapters.embeddings import DenseSparse
from ontology.config import Settings
from ontology.exceptions import ExtractionError
from ontology.ingest.extractor import (
    ExtractedEntity,
    ExtractedTriple,
    ExtractionResult,
)
from ontology.ingest.loader import source_uri_for
from ontology.ingest.pipeline import IngestPipeline
from ontology.ontology import EntityType, Predicate

DOC = "# Doc\n\nFirst section.\n\n## Details\n\nSecond section.\n"


def make_pipeline():
    llm = Mock()
    graph = Mock()
    vector = Mock()
    embedder = Mock(vector_size=4)
    embedder.embed_documents.side_effect = lambda texts: [
        DenseSparse(dense=[0.1] * 4, sparse_indices=[1], sparse_values=[1.0]) for _ in texts
    ]
    pipeline = IngestPipeline(
        Settings(_env_file=None),
        llm=llm,
        graph=graph,
        vector=vector,
        embedder=embedder,
    )
    return pipeline, llm, graph, vector


def owns_result() -> ExtractionResult:
    return ExtractionResult(
        entities=[
            ExtractedEntity(type=EntityType.TEAM, name="Payments"),
            ExtractedEntity(type=EntityType.SERVICE, name="Checkout"),
        ],
        triples=[ExtractedTriple(subject="Payments", predicate=Predicate.OWNS, object="Checkout")],
    )


def write_doc(tmp_path, text: str = DOC):
    doc = tmp_path / "doc.md"
    doc.write_text(text)
    return doc


class TestIngestFile:
    def test_deletes_stale_state_before_upserting(self, tmp_path):
        pipeline, llm, graph, vector = make_pipeline()
        llm.extract.return_value = owns_result()
        doc = write_doc(tmp_path)

        pipeline.ingest_file(doc)

        uri = source_uri_for(doc)
        graph.delete_document_edges.assert_called_once_with(uri)
        vector_calls = [call[0] for call in vector.mock_calls]
        assert vector_calls.index("delete_by_source") < vector_calls.index("upsert_chunks")

    def test_report_counts_and_chunk_entity_ids(self, tmp_path):
        pipeline, llm, graph, vector = make_pipeline()
        llm.extract.return_value = owns_result()
        doc = write_doc(tmp_path)

        report = pipeline.ingest_file(doc)

        assert report.chunks == 2
        assert report.triples_accepted == 1
        assert report.triples_rejected == 0
        assert report.entities == 2
        upserted_chunks = vector.upsert_chunks.call_args.args[0]
        assert upserted_chunks[0].entity_ids == ["service:checkout", "team:payments"]
        assert graph.upsert_triple.call_count == 1

    def test_reingestion_repeats_delete_and_upsert(self, tmp_path):
        pipeline, llm, graph, vector = make_pipeline()
        llm.extract.return_value = owns_result()
        doc = write_doc(tmp_path)

        first = pipeline.ingest_file(doc)
        second = pipeline.ingest_file(doc)

        assert first == second
        assert graph.delete_document_edges.call_count == 2
        assert vector.delete_by_source.call_count == 2

    def test_duplicate_facts_keep_one_edge(self, tmp_path):
        pipeline, llm, graph, _ = make_pipeline()
        llm.extract.return_value = owns_result()  # same fact from both chunks
        doc = write_doc(tmp_path)

        report = pipeline.ingest_file(doc)

        assert report.triples_accepted == 1
        assert report.triples_deduplicated == 1
        assert graph.upsert_triple.call_count == 1

    def test_extraction_failure_is_counted_and_skipped(self, tmp_path):
        pipeline, llm, graph, vector = make_pipeline()
        llm.extract.side_effect = ExtractionError("schema failed twice")
        doc = write_doc(tmp_path)

        report = pipeline.ingest_file(doc)

        assert report.extraction_failures == 2
        assert report.triples_accepted == 0
        graph.upsert_triple.assert_not_called()
        # chunks are still embedded and searchable even without extracted facts
        vector.upsert_chunks.assert_called_once()

    def test_rejected_triples_never_reach_the_graph(self, tmp_path):
        pipeline, llm, graph, _ = make_pipeline()
        llm.extract.return_value = ExtractionResult(
            entities=[ExtractedEntity(type=EntityType.TEAM, name="Payments")],
            triples=[
                ExtractedTriple(subject="Payments", predicate=Predicate.CAUSED_BY, object="Ghost")
            ],
        )
        doc = write_doc(tmp_path)

        report = pipeline.ingest_file(doc)

        assert report.triples_rejected == 2  # one per chunk
        graph.upsert_triple.assert_not_called()

    def test_empty_document_is_skipped_after_cleanup(self, tmp_path):
        pipeline, llm, _, vector = make_pipeline()
        doc = write_doc(tmp_path, "")

        report = pipeline.ingest_file(doc)

        assert report.chunks == 0
        llm.extract.assert_not_called()
        vector.upsert_chunks.assert_not_called()


class TestIngestPath:
    def test_aggregates_file_reports(self, tmp_path):
        pipeline, llm, _, _ = make_pipeline()
        llm.extract.return_value = owns_result()
        (tmp_path / "a.md").write_text("# A\n\nbody a\n")
        (tmp_path / "b.md").write_text("# B\n\nbody b\n")

        report = pipeline.ingest_path(tmp_path)

        assert report.files == 2
        assert report.chunks == 2
        assert report.triples_accepted == 2
