"""Unit tests for the structure-aware Markdown chunker."""

import uuid

from ontology.ingest.chunker import chunk_markdown, prefixed_text

DOC = """# ADR-001: Session Cache

Some preamble text.

## Context

Checkout keeps sessions in memory.

## Decision

Move to Sessions Redis.

### Rollout

Gradual.
"""


class TestChunkMarkdown:
    def test_heading_paths_track_structure(self):
        paths = [chunk.heading_path for chunk in chunk_markdown(DOC, "corpus/adr-001.md")]
        assert paths == [
            "ADR-001: Session Cache",
            "ADR-001: Session Cache > Context",
            "ADR-001: Session Cache > Decision",
            "ADR-001: Session Cache > Decision > Rollout",
        ]

    def test_ids_are_deterministic_uuid5(self):
        first = chunk_markdown(DOC, "corpus/adr-001.md")
        second = chunk_markdown(DOC, "corpus/adr-001.md")
        assert [chunk.id for chunk in first] == [chunk.id for chunk in second]
        assert first[0].id == str(uuid.uuid5(uuid.NAMESPACE_URL, "corpus/adr-001.md#0"))

    def test_ids_change_with_source_uri(self):
        assert chunk_markdown(DOC, "a.md")[0].id != chunk_markdown(DOC, "b.md")[0].id

    def test_heading_only_sections_produce_no_chunk(self):
        chunks = chunk_markdown("# A\n\n## B\n\n## C\n\nbody\n", "s.md")
        assert len(chunks) == 1
        assert chunks[0].heading_path == "A > C"
        assert chunks[0].text == "body"

    def test_empty_document_produces_no_chunks(self):
        assert chunk_markdown("", "empty.md") == []

    def test_document_without_headings_is_one_chunk(self):
        chunks = chunk_markdown("just some text\n", "plain.md")
        assert len(chunks) == 1
        assert chunks[0].heading_path == ""


class TestPrefixedText:
    def test_includes_source_and_heading_path(self):
        chunk = chunk_markdown(DOC, "corpus/adr-001.md")[1]
        text = prefixed_text(chunk)
        assert text.startswith("corpus/adr-001.md > ADR-001: Session Cache > Context\n\n")
        assert "Checkout keeps sessions in memory." in text

    def test_no_heading_path_means_source_only(self):
        chunk = chunk_markdown("plain text\n", "plain.md")[0]
        assert prefixed_text(chunk) == "plain.md\n\nplain text"
