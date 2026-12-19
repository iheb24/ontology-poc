"""Controlled original chunks and deterministic SDK-to-golden evidence mapping."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal, Sequence

from graphrag_sdk import TextChunk
from graphrag_sdk.ingestion.chunking_strategies.callable_chunking import CallableChunking
from pydantic import BaseModel, Field

from ontology.ingest.chunker import chunk_markdown, prefixed_text
from ontology.ingest.loader import iter_documents, load_document, source_uri_for
from ontology.models import Chunk


class EvidenceMappingError(ValueError):
    """The SDK graph cannot be mapped safely onto original golden evidence."""


@dataclass(frozen=True)
class ControlledChunk:
    chunk: Chunk
    prefixed_text: str
    text_sha256: str

    @classmethod
    def from_chunk(cls, chunk: Chunk) -> ControlledChunk:
        text = prefixed_text(chunk)
        return cls(
            chunk=chunk,
            prefixed_text=text,
            text_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        )

    @property
    def source_uri(self) -> str:
        return self.chunk.source_uri

    @property
    def index(self) -> int:
        return self.chunk.index

    @property
    def label(self) -> str:
        return f"{self.source_uri}#{self.index}"

    @property
    def original_id(self) -> str:
        return self.chunk.id

    @property
    def raw_text_sha256(self) -> str:
        return hashlib.sha256(self.chunk.text.encode("utf-8")).hexdigest()


class GraphChunkRow(BaseModel):
    document_path: str = Field(min_length=1)
    index: int = Field(ge=0)
    sdk_id: str = Field(min_length=1)
    text: str = Field(min_length=1)


@dataclass(frozen=True)
class EvidenceMap:
    by_sdk_id: dict[str, ControlledChunk]
    by_label: dict[str, ControlledChunk]
    sdk_id_by_label: dict[str, str]

    def original_for_sdk(self, sdk_id: str) -> ControlledChunk:
        try:
            return self.by_sdk_id[sdk_id]
        except KeyError as exc:
            raise EvidenceMappingError(f"unmapped SDK chunk ID: {sdk_id}") from exc

    def map_ordered(self, sdk_ids: Iterable[str]) -> list[ControlledChunk]:
        ids = list(sdk_ids)
        duplicates = sorted({sdk_id for sdk_id in ids if ids.count(sdk_id) > 1})
        if duplicates:
            raise EvidenceMappingError(f"duplicate retrieved SDK chunk IDs: {duplicates}")
        return [self.original_for_sdk(sdk_id) for sdk_id in ids]


def original_chunks(text: str, source_uri: str) -> list[ControlledChunk]:
    return [ControlledChunk.from_chunk(chunk) for chunk in chunk_markdown(text, source_uri)]


def build_original_manifest(corpus_dir: Path) -> list[ControlledChunk]:
    records = []
    for path in iter_documents(corpus_dir):
        source_uri = source_uri_for(path)
        records.extend(original_chunks(load_document(path), source_uri))
    return records


def manifest_sha256(records: Sequence[ControlledChunk]) -> str:
    canonical = "".join(
        f"{record.label}\t{record.original_id}\t{record.text_sha256}\n" for record in records
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def controlled_chunker(
    source_uri: str,
    *,
    chunk_mode: Literal["prefixed", "raw"] = "prefixed",
) -> CallableChunking:
    if chunk_mode not in {"prefixed", "raw"}:
        raise ValueError(f"unknown chunk_mode: {chunk_mode!r}")

    def split(text: str) -> list[str]:
        records = original_chunks(text, source_uri)
        if chunk_mode == "raw":
            return [record.chunk.text for record in records]
        return [record.prefixed_text for record in records]

    strategy_name = "original_raw_markdown" if chunk_mode == "raw" else "original_prefixed_markdown"
    return CallableChunking(split, strategy_name=strategy_name)


def controlled_text_chunks(text: str, source_uri: str) -> list[TextChunk]:
    return [
        TextChunk(text=record.prefixed_text, index=record.index)
        for record in original_chunks(text, source_uri)
    ]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise EvidenceMappingError(message)


def build_evidence_map(
    original: Sequence[ControlledChunk],
    graph_rows: Sequence[GraphChunkRow],
    *,
    expected_labels: Iterable[str] = (),
    chunk_mode: Literal["prefixed", "raw"] = "prefixed",
) -> EvidenceMap:
    if chunk_mode not in {"prefixed", "raw"}:
        raise ValueError(f"unknown chunk_mode: {chunk_mode!r}")
    by_label: dict[str, ControlledChunk] = {}
    for record in original:
        _require(record.label not in by_label, f"duplicate original label: {record.label}")
        by_label[record.label] = record

    expected_documents = {record.source_uri for record in original}
    actual_documents = {row.document_path for row in graph_rows}
    _require(
        actual_documents == expected_documents,
        "document mismatch: "
        f"missing={sorted(expected_documents - actual_documents)}, "
        f"extra={sorted(actual_documents - expected_documents)}",
    )
    _require(
        len(graph_rows) == len(original),
        f"chunk count mismatch: expected {len(original)}, got {len(graph_rows)}",
    )

    by_sdk_id: dict[str, ControlledChunk] = {}
    sdk_id_by_label: dict[str, str] = {}
    rows_by_document: dict[str, list[GraphChunkRow]] = {}
    for row in graph_rows:
        label = f"{row.document_path}#{row.index}"
        record = by_label.get(label)
        _require(record is not None, f"graph chunk has no original mapping: {label}")
        _require(row.sdk_id not in by_sdk_id, f"duplicate SDK chunk ID: {row.sdk_id}")
        _require(label not in sdk_id_by_label, f"duplicate graph chunk label: {label}")
        actual_hash = hashlib.sha256(row.text.encode("utf-8")).hexdigest()
        expected_hash = record.raw_text_sha256 if chunk_mode == "raw" else record.text_sha256
        _require(
            actual_hash == expected_hash,
            f"controlled text mismatch for {label} ({row.sdk_id})",
        )
        by_sdk_id[row.sdk_id] = record
        sdk_id_by_label[label] = row.sdk_id
        rows_by_document.setdefault(row.document_path, []).append(row)

    for source_uri, document_rows in rows_by_document.items():
        actual_indices = sorted(row.index for row in document_rows)
        _require(
            actual_indices == list(range(len(actual_indices))),
            f"noncontiguous chunk indices for {source_uri}: {actual_indices}",
        )

    missing_expected = sorted(set(expected_labels) - set(sdk_id_by_label))
    _require(not missing_expected, f"golden evidence missing from map: {missing_expected}")
    _require(
        set(by_sdk_id) == set(sdk_id_by_label.values()),
        "SDK-to-original mapping is not bijective",
    )
    return EvidenceMap(
        by_sdk_id=by_sdk_id,
        by_label=by_label,
        sdk_id_by_label=sdk_id_by_label,
    )
