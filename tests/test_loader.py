"""Unit tests for document loading."""

import pytest

from ontology.exceptions import IngestError
from ontology.ingest.loader import (
    iter_documents,
    load_document,
    source_uri_for,
)


class TestLoadDocument:
    def test_markdown_is_read_directly(self, tmp_path):
        doc = tmp_path / "doc.md"
        doc.write_text("# Title\n\nbody\n")
        assert load_document(doc) == "# Title\n\nbody\n"

    def test_html_becomes_markdownish_text(self, tmp_path):
        doc = tmp_path / "doc.html"
        doc.write_text(
            "<html><head><style>body{}</style></head><body>"
            "<h1>Title</h1><p>First.</p><h2>Section</h2><p>Second.</p>"
            "<script>var x = 1;</script>"
            "</body></html>"
        )
        text = load_document(doc)
        assert "# Title" in text
        assert "## Section" in text
        assert "First." in text and "Second." in text
        assert "var x" not in text

    def test_unsupported_type_raises(self, tmp_path):
        doc = tmp_path / "doc.txt"
        doc.write_text("plain")
        with pytest.raises(IngestError, match="unsupported document type"):
            load_document(doc)

    def test_docling_extra_message_for_pdf(self, tmp_path, monkeypatch):
        import builtins

        doc = tmp_path / "doc.pdf"
        doc.write_bytes(b"%PDF-1.4 fake")
        real_import = builtins.__import__

        def no_docling(name, *args, **kwargs):
            if name.startswith("docling"):
                raise ImportError("No module named 'docling'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", no_docling)
        with pytest.raises(IngestError, match="docling extra"):
            load_document(doc)


class TestIterDocuments:
    def test_single_file_is_yielded(self, tmp_path):
        doc = tmp_path / "a.md"
        doc.write_text("x")
        assert list(iter_documents(doc)) == [doc]

    def test_directory_walk_filters_and_sorts(self, tmp_path):
        (tmp_path / "b.md").write_text("x")
        (tmp_path / "a.md").write_text("x")
        (tmp_path / "skip.txt").write_text("x")
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "c.markdown").write_text("x")
        found = [p.name for p in iter_documents(tmp_path)]
        assert found == ["a.md", "b.md", "c.markdown"]


class TestSourceUri:
    def test_relative_to_cwd_when_possible(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        doc = tmp_path / "corpus" / "adr.md"
        doc.parent.mkdir()
        doc.write_text("x")
        assert source_uri_for(doc) == "corpus/adr.md"

    def test_absolute_path_outside_cwd(self, tmp_path):
        doc = tmp_path / "elsewhere.md"
        doc.write_text("x")
        assert source_uri_for(doc) == doc.as_posix()
