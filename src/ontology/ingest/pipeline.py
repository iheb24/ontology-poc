"""The ingestion pipeline: load → chunk → extract → delete stale → upsert.

Idempotency rule: before a (possibly changed) document is re-ingested,
every edge and chunk its previous version produced is deleted first —
updated documents never leave orphan edges or stale vectors behind.

One edge per (subject, predicate, object) is kept per ingest run: when
several chunks state the same fact, the first chunk's provenance wins.
"""

from pathlib import Path

from pydantic import BaseModel

from ontology.adapters.embeddings import Embedder, build_embedder
from ontology.adapters.graph import FalkorGraphStore
from ontology.adapters.llm import OpenAICompatibleLLM
from ontology.adapters.vector import QdrantVectorStore
from ontology.config import Settings
from ontology.exceptions import ExtractionError
from ontology.ingest.chunker import chunk_markdown, prefixed_text
from ontology.ingest.extractor import FactExtractor
from ontology.ingest.loader import iter_documents, load_document, source_uri_for
from ontology.ontology import Triple


class IngestReport(BaseModel):
    files: int = 0
    chunks: int = 0
    entities: int = 0
    triples_accepted: int = 0
    triples_rejected: int = 0
    triples_deduplicated: int = 0
    extraction_failures: int = 0


class IngestPipeline:
    def __init__(
        self,
        settings: Settings,
        *,
        llm: OpenAICompatibleLLM | None = None,
        graph: FalkorGraphStore | None = None,
        vector: QdrantVectorStore | None = None,
        embedder: Embedder | None = None,
        use_curated_aliases: bool = True,
    ) -> None:
        self._graph = graph or FalkorGraphStore(settings)
        self._vector = vector or QdrantVectorStore(settings)
        self._embedder = embedder or build_embedder(settings)
        self._extractor = FactExtractor(
            llm or OpenAICompatibleLLM(settings),
            use_curated_aliases=use_curated_aliases,
        )

    def ingest_path(self, path: Path) -> IngestReport:
        report = IngestReport()
        for document in iter_documents(path):
            file_report = self.ingest_file(document)
            report.files += 1
            report.chunks += file_report.chunks
            report.entities += file_report.entities
            report.triples_accepted += file_report.triples_accepted
            report.triples_rejected += file_report.triples_rejected
            report.triples_deduplicated += file_report.triples_deduplicated
            report.extraction_failures += file_report.extraction_failures
        return report

    def ingest_file(self, path: Path) -> IngestReport:
        report = IngestReport(files=1)
        source_uri = source_uri_for(path)
        chunks = chunk_markdown(load_document(path), source_uri)
        self._vector.ensure_collection(self._embedder.vector_size)
        # Idempotency: drop whatever the previous version of this document
        # produced before writing the new version.
        self._graph.delete_document_edges(source_uri)
        self._vector.delete_by_source(source_uri)
        if not chunks:
            return report

        triples: list[Triple] = []
        for chunk in chunks:
            try:
                outcome = self._extractor.extract_chunk(chunk)
            except ExtractionError:
                report.extraction_failures += 1
                continue
            chunk.entity_ids = outcome.entity_ids
            triples.extend(outcome.triples)
            report.triples_rejected += outcome.rejected

        vectors = self._embedder.embed_documents([prefixed_text(chunk) for chunk in chunks])
        self._vector.upsert_chunks(chunks, vectors)

        deduped = _dedupe_triples(triples)
        report.triples_deduplicated = len(triples) - len(deduped)
        for triple in deduped:
            self._graph.upsert_triple(triple)

        report.chunks = len(chunks)
        report.entities = len({entity_id for chunk in chunks for entity_id in chunk.entity_ids})
        report.triples_accepted = len(deduped)
        return report


def _dedupe_triples(triples: list[Triple]) -> list[Triple]:
    """One edge per (subject, predicate, object); first chunk's provenance wins."""
    seen: dict[tuple[str, str, str], Triple] = {}
    for triple in triples:
        key = (triple.subject.id, triple.predicate.value, triple.object.id)
        seen.setdefault(key, triple)
    return list(seen.values())
