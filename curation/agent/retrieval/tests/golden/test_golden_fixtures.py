"""Golden-fixture CI suite for the asset waterfall.

Each YAML case under ``cases/`` records the inputs for one article (study metadata, JATS XML,
landing HTML, accession text, and any fetched files described by *type* so no binaries are
checked in) and the expectations for the resulting :class:`RetrievalManifest`.

CI fails if, for any implemented fixture:
  * an expected label / asset type is not resolved,
  * a fetched asset fails validation when the fixture did not expect it,
  * duplicate assets are over-counted (same normalized label+type appears twice),
  * an asset is missing an access-status value, or
  * the recorded manifest snapshot (status / labels / asset types / asset count) changes.

The index ``config/golden_fixtures.yaml`` also lists *planned* fixtures (the full publisher /
asset-type / domain coverage matrix); those are reported as skips, never silently passed.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest
import yaml

from retrieval_agent.assets.models import AssetAccessStatus  # noqa: F401  (vocab reference)
from retrieval_agent.assets.normalize import normalize_label
from retrieval_agent.assets.pipeline import AssetPipeline
from retrieval_agent.config import default_base_dir, load_config
from retrieval_agent.models import (
    ArtifactRecord,
    CanonicalStudyRecord,
    FetchedFile,
    LicenseRecord,
    StructuredTextArtifact,
)

CASES_DIR = Path(__file__).resolve().parent / "cases"
_ACCESS_VOCAB = {"open", "requires_institution", "requires_free_account", "requires_authorization",
                 "controlled_access", "embargoed", "not_found", "unknown"}


class _FakeLog:
    def log(self, **kw):
        pass


class _FakeHttp:
    def __init__(self, text_by_ns, head_200, download_ok=None):
        self.text_by_ns = text_by_ns
        self.head_200 = set(head_200)
        # URLs the supplement fetcher is allowed to "download" — it writes valid bytes by extension,
        # so a fixture that lists its supplement URLs here exercises the real fetch+validate path.
        self.download_ok = set(download_ok or [])

    def get_text(self, url, *, params=None, namespace="http", use_cache=True):
        return self.text_by_ns.get(namespace), False

    def get_json(self, url, *, params=None, namespace="http", use_cache=True):
        return None, False

    def head(self, url):
        return {"status": 200, "content_type": "application/octet-stream"} if url in self.head_200 \
            else {"status": 404, "content_length": None}

    def download(self, url, dest, headers=None):
        if url not in self.download_ok:
            return {"ok": False, "failure_reason": "http_404", "local_path": None}
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        ext = url.rsplit(".", 1)[-1].lower() if "." in url else ""
        _make_file(Path(dest), {"xlsx": "valid_xlsx", "zip": "valid_zip",
                                "pdf": "valid_pdf"}.get(ext, "other"))
        return {"ok": True, "local_path": str(dest), "file_size": Path(dest).stat().st_size,
                "sha256": "y" * 8}


def _make_file(path: Path, kind: str) -> None:
    if kind == "valid_xlsx":
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("[Content_Types].xml", "<Types/>")
            zf.writestr("xl/workbook.xml", "<workbook/>")
    elif kind == "valid_pdf":
        path.write_bytes(b"%PDF-1.7\n1 0 obj<<>>endobj\n%%EOF\n")
    elif kind == "valid_zip":
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("data.csv", "a,b\n1,2\n")
    elif kind == "login_html":
        path.write_bytes(b"<!doctype html><html><body>Please sign in for institutional "
                         b"access to purchase.</body></html>")
    else:
        path.write_bytes(b"data")


def _load_cases():
    if not CASES_DIR.exists():
        return []
    return sorted(CASES_DIR.glob("*.yaml"))


def _build_inputs(case: dict, tmp_path: Path):
    study = CanonicalStudyRecord(**case["study"])
    artifacts, files = [], []
    for i, a in enumerate(case.get("artifacts", []) or []):
        art = ArtifactRecord(
            artifact_id=f"artifact_{i}", study_id=study.study_id, kind=a["kind"],
            label=a.get("label"), url=a.get("url"), normalized_url=a.get("url"),
            source_adapter=a.get("source_adapter", "publisher"),
            license=LicenseRecord(access_status=a.get("access", "unknown"),
                                  license_name=a.get("license")),
        )
        artifacts.append(art)
        if a.get("file"):
            fp = tmp_path / f"{art.artifact_id}_{Path(a['url']).name or 'f.bin'}"
            _make_file(fp, a["file"])
            files.append(FetchedFile(
                artifact_id=art.artifact_id, file_id=f"file_{i}", fetch_status="fetched",
                local_path=str(fp), sha256="x" * 8, file_size=fp.stat().st_size,
                inferred_type=a.get("inferred_type"), normalized_filename=fp.name,
                mime_type=a.get("mime_type"),
            ))
    structured = None
    if case.get("corpus"):
        md = tmp_path / "doc.md"
        md.write_text(case["corpus"], encoding="utf-8")
        structured = [StructuredTextArtifact(artifact_id="artifact_text", status="converted",
                                             markdown_path=str(md))]
    http = _FakeHttp(case.get("http", {}) or {}, case.get("head_200", []) or [],
                     download_ok=case.get("download_ok", []) or [])
    return study, artifacts, files, structured, http


@pytest.fixture(scope="module")
def cfg():
    # Disable external OA so golden runs are fully offline + deterministic.
    c = load_config(default_base_dir())
    c.extraction.setdefault("assets", {})
    c.extraction["assets"]["enable_unpaywall"] = False
    c.extraction["assets"]["enable_openalex"] = False
    # These fixtures exercise asset/supplement resolution, not full-text retrieval, so they do not
    # model a fetched manuscript — opt out of the manuscript-presence gap (as with external OA).
    c.extraction["assets"]["require_manuscript"] = False
    # Fixture files are a few bytes each, so the volume backstop would flag every case.
    c.extraction["assets"]["require_retrieval_floor"] = False
    return c


@pytest.mark.parametrize("case_path", _load_cases(), ids=lambda p: p.stem)
def test_golden_fixture(case_path, cfg, tmp_path):
    case = yaml.safe_load(case_path.read_text())
    study, artifacts, files, structured, http = _build_inputs(case, tmp_path)

    result = AssetPipeline(cfg, http, _FakeLog()).run(study, artifacts, files, structured,
                                                      snippet_dir=tmp_path / "snip")
    m = result.manifest
    expect = case.get("expect", {}) or {}

    resolved_labels = {a.normalized_label or normalize_label(a.label)
                       for a in m.assets if (a.normalized_label or normalize_label(a.label))}
    resolved_types = {a.asset_type for a in m.assets}

    # 1. Expected assets found.
    for lbl in expect.get("labels_superset", []) or []:
        assert lbl in resolved_labels, f"missing expected label {lbl!r} in {resolved_labels}"
    for at in expect.get("asset_types_superset", []) or []:
        assert at in resolved_types, f"missing expected asset_type {at!r} in {resolved_types}"
    if "min_assets" in expect:
        assert len(m.assets) >= expect["min_assets"]

    # 2. Fetched assets validate (unless the fixture expects a block page).
    allow_fail = set(expect.get("allow_validation_failures", []) or [])
    for a in m.assets:
        if a.local_path and a.validated is False:
            assert (a.normalized_label or a.label) in allow_fail or "*" in allow_fail, \
                f"unexpected validation failure for {a.label}: {a.failure_reason}"

    # 3. No duplicate (label, type) over-counting.
    seen = set()
    for a in m.assets:
        nl = a.normalized_label or normalize_label(a.label)
        if nl:
            key = (nl, a.asset_type)
            assert key not in seen, f"duplicate asset over-counted: {key}"
            seen.add(key)

    # 4. Every asset has a valid access status.
    for a in m.assets:
        assert a.access_status in _ACCESS_VOCAB, f"bad access status {a.access_status!r}"

    # 5. Manifest snapshot stability.
    snap = case.get("snapshot")
    if snap:
        if "status" in snap:
            assert m.status == snap["status"], f"status drift: {m.status} != {snap['status']}"
        if "labels" in snap:
            assert sorted(resolved_labels) == sorted(snap["labels"]), "label set drift"
        if "asset_types" in snap:
            assert sorted(resolved_types) == sorted(snap["asset_types"]), "asset_type set drift"
        if "n_assets" in snap:
            assert len(m.assets) == snap["n_assets"], "asset count drift"


def test_planned_fixtures_reported():
    """The coverage index lists planned fixtures so missing coverage is visible, not silent."""
    idx = yaml.safe_load((default_base_dir() / "config" / "golden_fixtures.yaml").read_text())
    implemented = {p.stem for p in _load_cases()}
    planned = []
    for group in ("publisher_fixtures", "asset_type_fixtures", "domain_fixtures"):
        for entry in idx.get(group, []):
            if entry["status"] == "implemented":
                assert entry["name"] in implemented, \
                    f"index marks {entry['name']} implemented but no case file exists"
            else:
                planned.append(entry["name"])
    # Document (not fail) the remaining planned coverage.
    if planned:
        pytest.skip(f"{len(planned)} planned golden fixtures not yet recorded: {planned}")
