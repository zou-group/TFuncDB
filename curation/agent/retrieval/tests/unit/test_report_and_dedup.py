"""Report 'Full text' section + Docling content-address dedup (both offline, stubbed)."""

from __future__ import annotations

from types import SimpleNamespace

from retrieval_agent import orchestrator as o
from retrieval_agent.models import StructuredTextArtifact


# --------------------------------------------------------------------------------------
# _full_text_block: name the manuscript full text with concrete paths
# --------------------------------------------------------------------------------------
def _asset(**kw):
    kw.setdefault("source", "x")
    return SimpleNamespace(**kw)


def test_full_text_block_lists_xml_markdown_pdf_excludes_supplement():
    manifest = SimpleNamespace(assets=[
        _asset(asset_type="article", file_type="xml",
               url="https://ebi/PMC1/fullTextXML", local_path="/x.xml",
               size_bytes=300, checksum="ck_xml", source="pmc_oa"),
        _asset(asset_type="article", file_type="pdf", url="https://nature/x.pdf",
               local_path="/x.pdf", size_bytes=40000, checksum="ck_pdf", source="publisher_api"),
        _asset(asset_type="supplement", file_type="pdf", url="https://nature/s.pdf",
               local_path="/s.pdf", size_bytes=5000, checksum="ck_supp", source="landing_harvest"),
    ])
    inv = SimpleNamespace(
        files=[
            SimpleNamespace(artifact_id="pdfart", sha256="ck_pdf"),
            SimpleNamespace(artifact_id="suppart", sha256="ck_supp"),
        ],
        structured_text=[
            SimpleNamespace(artifact_id="pdfart", status="converted",
                            markdown_path="/x.md", n_chars=162000),
            SimpleNamespace(artifact_id="suppart", status="converted",
                            markdown_path="/s.md", n_chars=2000),  # supplement — must be excluded
        ],
    )
    text = "\n".join(o._full_text_block(inv, manifest))
    assert "## Full text" in text
    assert "/x.xml" in text and "JATS XML" in text
    assert "/x.md" in text                      # manuscript markdown included
    assert "/s.md" not in text                  # supplement markdown excluded
    assert "/x.pdf" in text


def test_full_text_block_handles_nothing_retrieved():
    manifest = SimpleNamespace(assets=[
        _asset(asset_type="supplement", file_type="pdf", url="u", local_path="/s.pdf",
               size_bytes=1, checksum="c"),
    ])
    inv = SimpleNamespace(files=[], structured_text=[])
    text = "\n".join(o._full_text_block(inv, manifest))
    assert "## Full text" in text and "None openly retrieved" in text


def test_full_text_block_empty_without_manifest():
    assert o._full_text_block(SimpleNamespace(files=[], structured_text=[]), None) == []


# --------------------------------------------------------------------------------------
# _convert_pdfs: identical SHA256 is converted once, the duplicate reuses it
# --------------------------------------------------------------------------------------
class _FakeConverter:
    calls = 0

    def __init__(self, cfg, events):
        pass

    available = True

    def ensure_available(self, auto_install=True):  # pragma: no cover - not reached
        pass

    def convert(self, local_path, md_out, json_out, *, artifact_id=None, file_id=None):
        _FakeConverter.calls += 1
        return StructuredTextArtifact(
            artifact_id=artifact_id, file_id=file_id, status="converted",
            markdown_path=str(md_out), docling_json_path=str(json_out),
            n_chars=100, n_captions=1,
        )


def test_convert_pdfs_dedups_identical_sha256(tmp_path, monkeypatch):
    monkeypatch.setattr(o, "DoclingConverter", _FakeConverter)
    _FakeConverter.calls = 0

    artifacts = [SimpleNamespace(artifact_id="a1", kind="pdf"),
                 SimpleNamespace(artifact_id="a2", kind="pdf")]
    # Same bytes fetched from two URLs -> identical sha256.
    files = [
        SimpleNamespace(artifact_id="a1", file_id="file_x", fetch_status="fetched",
                        local_path=str(tmp_path / "a.pdf"), mime_type="application/pdf",
                        sha256="DEADBEEF"),
        SimpleNamespace(artifact_id="a2", file_id="file_x", fetch_status="fetched",
                        local_path=str(tmp_path / "b.pdf"), mime_type="application/pdf",
                        sha256="DEADBEEF"),
    ]
    fake_self = SimpleNamespace(
        cfg=SimpleNamespace(outputs_dir=tmp_path),
        log=SimpleNamespace(info=lambda *a, **k: None),
    )
    events = SimpleNamespace(log=lambda **k: None)
    opts = SimpleNamespace(ensure_docling=False)
    study = SimpleNamespace(study_id="s1")

    out = o.Orchestrator._convert_pdfs(fake_self, study, artifacts, files, events, opts)

    assert _FakeConverter.calls == 1                 # Docling ran once, not twice
    assert [s.status for s in out] == ["converted", "skipped"]
    assert out[1].markdown_path == out[0].markdown_path   # dup reuses the canonical conversion
    assert "duplicate of a1" in (out[1].failure_reason or "")
    assert out[1].n_chars == out[0].n_chars               # stats carried over for the report
