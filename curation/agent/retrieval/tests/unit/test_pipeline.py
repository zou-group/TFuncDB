"""Offline integration test for the asset waterfall (AssetPipeline) with a fake HTTP layer."""

from __future__ import annotations

import zipfile

import pytest

from retrieval_agent.assets.pipeline import AssetPipeline
from retrieval_agent.models import (
    ArtifactRecord,
    CanonicalStudyRecord,
    FetchedFile,
    LicenseRecord,
    StructuredTextArtifact,
)


class FakeLog:
    def log(self, **kw):
        pass


class FakeHttp:
    """Namespace-aware fake: serves JATS XML + landing HTML, all HEAD probes miss."""

    def __init__(self, text_by_ns=None):
        self.text_by_ns = text_by_ns or {}

    def get_text(self, url, *, params=None, namespace="http", use_cache=True):
        return self.text_by_ns.get(namespace), False

    def get_json(self, url, *, params=None, namespace="http", use_cache=True):
        return None, False

    def head(self, url):
        return {"status": 404}


JATS_XML = """<article xmlns:xlink="http://www.w3.org/1999/xlink">
  <back><sec sec-type="supplementary-material">
    <supplementary-material id="m1"><label>Table S1</label>
      <media xlink:href="mmc1.xlsx"/></supplementary-material>
    <supplementary-material id="m2"><label>Table S2</label>
      <media xlink:href="mmc2.xlsx"/></supplementary-material>
  </sec>
  <sec><title>Data Availability</title>
    <p>Data are in GEO under GSE119450; code at https://github.com/lab/screen.</p></sec>
  </back></article>"""


def _study(**kw):
    kw.setdefault("study_id", "study_test01")
    kw.setdefault("best_canonical_identifier", "10.1016/j.cell.2018.10.024")
    return CanonicalStudyRecord(**kw)


def _supp_artifact(study, url):
    return ArtifactRecord(
        artifact_id="artifact_supp1", study_id=study.study_id, kind="supplement",
        label="Table S1", url=url, normalized_url=url, source_adapter="publisher",
        license=LicenseRecord(access_status="open", license_name="CC-BY-4.0"),
    )


def _make_xlsx(path):
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("xl/workbook.xml", "<workbook/>")


@pytest.fixture()
def pipeline(cfg):
    http = FakeHttp({"epmc_jats": JATS_XML})
    return AssetPipeline(cfg, http, FakeLog())


def test_pipeline_builds_manifest_with_assets(pipeline, cfg, tmp_path):
    study = _study(doi="10.1016/j.cell.2018.10.024", pmcid="PMC6289223",
                   pmid="30449619", title="Genome-wide CRISPR screen in primary T cells",
                   accessions=["GSE119450"],
                   landing_page_url="https://doi.org/10.1016/j.cell.2018.10.024")
    # A fetched supplement file (valid xlsx on disk).
    xlsx = tmp_path / "mmc1.xlsx"
    _make_xlsx(xlsx)
    art = _supp_artifact(study, "https://ars.els-cdn.com/content/image/mmc1.xlsx")
    fetched = FetchedFile(artifact_id=art.artifact_id, file_id="file_x", fetch_status="fetched",
                          local_path=str(xlsx), sha256="deadbeef", file_size=512,
                          inferred_type="xlsx", normalized_filename="mmc1.xlsx",
                          mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    md = tmp_path / "doc.md"
    md.write_text("Pooled CRISPR screen. See Supplementary Table 1 and Table S2. "
                  "MAGeCK gene-level analysis. Data in GSE119450.", encoding="utf-8")
    structured = [StructuredTextArtifact(artifact_id=art.artifact_id, status="converted",
                                         markdown_path=str(md))]

    result = pipeline.run(study, [art], [fetched], structured, snippet_dir=tmp_path / "snip")
    m = result.manifest

    types = {a.asset_type for a in m.assets}
    assert "supplement" in types
    # GEO accession mined from JATS + corpus.
    assert any(a.accession == "GSE119450" for a in m.assets)
    # code repo mined from data-availability section.
    assert any(a.asset_type == "code_repository" for a in m.assets)
    # The fetched xlsx validated.
    supp = next(a for a in m.assets if a.asset_type == "supplement" and a.local_path)
    assert supp.validated is True
    # Expected inventory picked up Table S1/S2 from JATS.
    assert {"tables1", "tables2"} <= m.expected_inventory.expected_labels
    # Screen modality detected.
    assert m.screen_check["is_screen"]
    # A published version is recorded.
    assert any(v.version_type == "published" for v in m.versions)


def test_pipeline_flags_missing_supplement(cfg, tmp_path):
    # No JATS (no pmcid): the PDF text mentions Table S1 AND Table S2 but only S1 was
    # resolved as an asset -> a gap is reported for S2.
    pipeline = AssetPipeline(cfg, FakeHttp(), FakeLog())
    study = _study(doi="10.1016/j.cell.2018.10.024", landing_page_url=None)
    art = ArtifactRecord(artifact_id="a1", study_id=study.study_id, kind="supplement",
                         label="Table S1", url="https://x/mmc1.xlsx",
                         normalized_url="https://x/mmc1.xlsx", source_adapter="publisher",
                         license=LicenseRecord(access_status="open"))
    md = tmp_path / "doc.md"
    md.write_text("Results in Supplementary Table 1 and Table S2.", encoding="utf-8")
    structured = [StructuredTextArtifact(artifact_id="a1", status="converted",
                                         markdown_path=str(md))]
    result = pipeline.run(study, [art], [], structured, snippet_dir=tmp_path / "snip")
    missing = {g.missing_label for g in result.manifest.gaps if g.missing_label}
    assert "tables2" in missing
    assert result.manifest.status in ("partial", "needs_manual_review")
