"""Ingestion: documents → chunks + validated triples → FalkorDB and Qdrant."""

from ontology.ingest.chunker import chunk_markdown, prefixed_text
from ontology.ingest.extractor import (
    ExtractedEntity,
    ExtractedTriple,
    ExtractionOutcome,
    ExtractionResult,
    FactExtractor,
    resolve_extraction,
)
from ontology.ingest.loader import iter_documents, load_document, source_uri_for
from ontology.ingest.pipeline import IngestPipeline, IngestReport

__all__ = [
    "ExtractedEntity",
    "ExtractedTriple",
    "ExtractionOutcome",
    "ExtractionResult",
    "FactExtractor",
    "IngestPipeline",
    "IngestReport",
    "chunk_markdown",
    "iter_documents",
    "load_document",
    "prefixed_text",
    "resolve_extraction",
    "source_uri_for",
]
