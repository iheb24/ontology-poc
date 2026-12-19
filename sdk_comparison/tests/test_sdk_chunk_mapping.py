import asyncio
from pathlib import Path

import pytest
from graphrag_sdk.core.context import Context

from eval.run_eval import load_dataset
from ontology.sdk_comparison.chunking import (
    EvidenceMappingError,
    GraphChunkRow,
    build_evidence_map,
    build_original_manifest,
    controlled_chunker,
    manifest_sha256,
    original_chunks,
)

ROOT = Path(__file__).resolve().parents[2]
DOC = "# A\n\nSame body.\n\n## B\n\nSame body.\n"


def fixture_records():
    return original_chunks(DOC, "corpus/test.md")


def graph_rows(records):
    return [
        GraphChunkRow(
            document_path=record.source_uri,
            index=record.index,
            sdk_id=f"sdk-{index}",
            text=record.prefixed_text,
        )
        for index, record in enumerate(records)
    ]


def test_original_corpus_manifest_and_golden_mapping(monkeypatch):
    monkeypatch.chdir(ROOT)
    records = build_original_manifest(ROOT / "corpus")
    assert len(records) == 218
    assert len({record.source_uri for record in records}) == 52
    assert (
        manifest_sha256(records)
        == "ddf2591973b0b2bfe6ef322f5e0877eacf1e6ad7b9ce2771313c32351df9122c"
    )

    questions = load_dataset()
    expected_labels = {label for question in questions for label in question.expected_chunks}
    assert len(expected_labels) == 57
    evidence = build_evidence_map(records, graph_rows(records), expected_labels=expected_labels)
    assert len(evidence.by_sdk_id) == 218
    assert evidence.original_for_sdk("sdk-217").label == records[-1].label


def test_controlled_chunker_uses_original_prefixed_text():
    records = fixture_records()
    strategy = controlled_chunker("corpus/test.md")
    chunks = asyncio.run(strategy.chunk(DOC, Context()))
    assert [chunk.text for chunk in chunks.chunks] == [record.prefixed_text for record in records]
    assert [chunk.index for chunk in chunks.chunks] == [0, 1]


def test_controlled_chunker_raw_mode_maps_bijectively_without_prefix():
    records = fixture_records()
    strategy = controlled_chunker("corpus/test.md", chunk_mode="raw")
    chunks = asyncio.run(strategy.chunk(DOC, Context()))
    assert [chunk.text for chunk in chunks.chunks] == [record.chunk.text for record in records]
    raw_rows = [
        GraphChunkRow(
            document_path=record.source_uri,
            index=record.index,
            sdk_id=f"sdk-{index}",
            text=record.chunk.text,
        )
        for index, record in enumerate(records)
    ]
    evidence = build_evidence_map(records, raw_rows, chunk_mode="raw")
    assert evidence.original_for_sdk("sdk-0").chunk.text == "Same body."


def test_ordered_mapping_and_duplicate_retrieval_failure():
    records = fixture_records()
    evidence = build_evidence_map(records, graph_rows(records))
    assert [record.index for record in evidence.map_ordered(["sdk-1", "sdk-0"])] == [1, 0]
    with pytest.raises(EvidenceMappingError, match="duplicate retrieved"):
        evidence.map_ordered(["sdk-0", "sdk-0"])
    with pytest.raises(EvidenceMappingError, match="unmapped SDK"):
        evidence.original_for_sdk("missing")


def test_identical_bodies_remain_distinct_by_document_and_index():
    records = fixture_records()
    assert records[0].chunk.text == records[1].chunk.text
    assert records[0].original_id != records[1].original_id
    evidence = build_evidence_map(records, graph_rows(records))
    assert evidence.original_for_sdk("sdk-0").index == 0
    assert evidence.original_for_sdk("sdk-1").index == 1


def test_duplicate_sdk_id_fails():
    records = fixture_records()
    rows = graph_rows(records)
    rows[1].sdk_id = rows[0].sdk_id
    with pytest.raises(EvidenceMappingError, match="duplicate SDK chunk ID"):
        build_evidence_map(records, rows)


def test_text_mismatch_fails():
    records = fixture_records()
    rows = graph_rows(records)
    rows[0].text = "changed"
    with pytest.raises(EvidenceMappingError, match="controlled text mismatch"):
        build_evidence_map(records, rows)


def test_missing_and_extra_chunks_fail():
    records = fixture_records()
    with pytest.raises(EvidenceMappingError, match="chunk count mismatch"):
        build_evidence_map(records, graph_rows(records)[:1])
    extra = GraphChunkRow(document_path="corpus/extra.md", index=0, sdk_id="extra", text="extra")
    with pytest.raises(EvidenceMappingError, match="document mismatch"):
        build_evidence_map(records, [*graph_rows(records), extra])


def test_wrong_index_and_golden_coverage_fail():
    records = fixture_records()
    rows = graph_rows(records)
    rows[1].index = 9
    with pytest.raises(EvidenceMappingError, match="no original mapping"):
        build_evidence_map(records, rows)
    with pytest.raises(EvidenceMappingError, match="golden evidence missing"):
        build_evidence_map(
            records,
            graph_rows(records),
            expected_labels=["corpus/missing.md#0"],
        )
