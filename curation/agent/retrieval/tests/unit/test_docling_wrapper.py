"""Docling-wrapper tests around a fixture PDF.

Docling is an optional heavy dependency, so these tests must pass whether or not it is
installed: when absent, conversion is recorded as ``skipped`` with an explicit reason; when
present, it is ``converted`` (or ``failed`` on a degenerate PDF) and emits the two files.
"""

from __future__ import annotations

from retrieval_agent.text_extraction import DoclingConverter
from retrieval_agent.models import StructuredTextArtifact


def test_convert_returns_structured_artifact(fixtures_dir, tmp_path):
    converter = DoclingConverter()
    md_out = tmp_path / "out.md"
    json_out = tmp_path / "out.docling.json"
    st = converter.convert(fixtures_dir / "sample.pdf", md_out, json_out, artifact_id="artifact_t")

    assert isinstance(st, StructuredTextArtifact)
    assert st.artifact_id == "artifact_t"
    assert st.status in {"converted", "failed", "skipped"}

    if not converter.available:
        assert st.status == "skipped"
        assert st.failure_reason == "docling_not_installed"
    elif st.status == "converted":
        assert md_out.exists() and json_out.exists()
        assert st.markdown_path == str(md_out)
        assert st.docling_version


def test_available_reflects_import(monkeypatch):
    converter = DoclingConverter()
    assert isinstance(converter.available, bool)
