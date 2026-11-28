"""Failed bytes leave the data path, and a near-empty retrieval is flagged.

Both cases come from the lineage audit (L0/L9):

* three MIC-003 supplements are HTML block pages saved as ``…MOESM9_ESM.xlsx``. Validation marked
  the *record*, but the bytes stayed in ``raw/`` where any ``glob("*.xlsx")`` returns a coin flip
  between a real workbook and an error page.
* NK-007 retrieved 8 files totalling 0.2 MB against a ~110 MB cohort median, and no gap fired
  because the expected inventory was itself empty.
"""

from __future__ import annotations

from retrieval_agent.assets.completeness import retrieval_floor_gap
from retrieval_agent.assets.models import ResearchAsset
from retrieval_agent.assets.validation import quarantine_invalid, validate_asset

_HTML_BLOCK = (b"<!doctype html>\n<html><head><title>Sign in</title></head>"
               b"<body>Please log in for institutional access</body></html>")


def _a(**kw):
    kw.setdefault("asset_id", "x")
    kw.setdefault("parent_article_id", "article_1")
    return ResearchAsset(**kw)


# -- quarantine ------------------------------------------------------------------------
def test_html_page_named_xlsx_is_moved_out_of_the_data_path(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    bad = raw / "supp_abc__41380_2025_2997_MOESM9_ESM.xlsx"
    bad.write_bytes(_HTML_BLOCK)

    asset = _a(asset_type="supplement", file_type="xlsx", local_path=str(bad))
    validate_asset(asset)

    assert asset.validated is False
    assert not bad.exists(), "the HTML page must not remain at its .xlsx path"
    assert list(raw.glob("*.xlsx")) == [], "raw/*.xlsx must no longer return an error page"
    moved = raw / "_invalid" / bad.name
    assert moved.exists() and moved.read_bytes() == _HTML_BLOCK, "bytes kept for forensics"
    assert asset.local_path == str(moved), "local_path follows the bytes"


def test_no_checksum_is_recorded_for_an_invalid_download(tmp_path):
    # The audit's worst finding was a published sha256 for bytes nobody had. A failed download
    # must never acquire one.
    bad = tmp_path / "s.xlsx"
    bad.write_bytes(_HTML_BLOCK)
    asset = _a(asset_type="supplement", file_type="xlsx", local_path=str(bad))
    validate_asset(asset)
    assert asset.checksum is None


def test_valid_file_is_left_alone(tmp_path):
    import zipfile

    ok = tmp_path / "real.xlsx"
    with zipfile.ZipFile(ok, "w") as zf:
        zf.writestr("xl/workbook.xml", "<workbook/>")
        zf.writestr("[Content_Types].xml", "<Types/>")
    asset = _a(asset_type="supplement", file_type="xlsx", local_path=str(ok))
    validate_asset(asset)
    assert asset.validated is True
    assert ok.exists() and asset.local_path == str(ok)
    assert asset.checksum, "a validated file does get a real, computed checksum"


def test_quarantine_is_idempotent_and_never_raises(tmp_path):
    bad = tmp_path / "_invalid" / "already.xlsx"
    bad.parent.mkdir()
    bad.write_bytes(_HTML_BLOCK)
    asset = _a(local_path=str(bad), validated=False)
    assert quarantine_invalid(asset) is None          # already quarantined
    assert quarantine_invalid(_a(local_path=None, validated=False)) is None
    assert quarantine_invalid(_a(local_path="/nope/missing.xlsx", validated=False)) is None
    assert quarantine_invalid(_a(local_path=str(bad), validated=True)) is None


def test_quarantine_can_be_disabled(tmp_path):
    bad = tmp_path / "s.xlsx"
    bad.write_bytes(_HTML_BLOCK)
    asset = _a(asset_type="supplement", file_type="xlsx", local_path=str(bad))
    validate_asset(asset, quarantine=False)
    assert asset.validated is False and bad.exists()


# -- retrieval floor -------------------------------------------------------------------
def test_near_empty_retrieval_is_flagged():
    # NK-007's shape: a handful of tiny files and nothing else.
    assets = [_a(asset_type="article", local_path="/raw/a.html", validated=True, size_bytes=90_000),
              _a(asset_type="supplement", local_path="/raw/b.txt", validated=True, size_bytes=1_200)]
    gap = retrieval_floor_gap(assets)
    assert gap is not None and gap.severity == "high"
    assert gap.evidence_source == "retrieval_floor"


def test_healthy_retrieval_is_not_flagged():
    assets = [_a(asset_type="article", local_path="/raw/a.pdf", validated=True, size_bytes=3_000_000),
              _a(asset_type="supplement", local_path="/raw/b.xlsx", validated=True,
                 size_bytes=19_725_629)]
    assert retrieval_floor_gap(assets) is None


def test_unvalidated_bytes_do_not_count_toward_the_floor():
    # A study whose only "content" failed validation is still an empty study.
    assets = [_a(asset_type="supplement", local_path="/raw/b.xlsx", validated=False,
                 size_bytes=50_000_000)] * 3
    assert retrieval_floor_gap(assets) is not None
