"""Tests for download validation."""

from __future__ import annotations

import zipfile

import pytest

from retrieval_agent.assets.models import ResearchAsset
from retrieval_agent.assets.validation import (
    detect_block_page,
    sniff_magic,
    validate_asset,
    validate_file,
)


def _write(tmp_path, name, data: bytes):
    p = tmp_path / name
    p.write_bytes(data)
    return p


def test_valid_pdf(tmp_path):
    p = _write(tmp_path, "a.pdf", b"%PDF-1.7\n1 0 obj\n...\n%%EOF\n")
    res = validate_file(p, declared_type="pdf")
    assert res.validated and res.detected_type == "pdf"
    assert res.checksum and res.size_bytes > 0
    assert res.access_status == "open"


def test_valid_xlsx(tmp_path):
    p = tmp_path / "t.xlsx"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("xl/workbook.xml", "<workbook/>")
    res = validate_file(p, declared_type="xlsx")
    assert res.validated and res.detected_type == "xlsx"


def test_html_login_page_detected(tmp_path):
    html = b"<!DOCTYPE html><html><head><title>Sign in</title></head><body>" \
           b"Please log in for institutional access to purchase this article.</body></html>"
    p = _write(tmp_path, "mmc1.xlsx", html)
    res = validate_file(p, declared_type="xlsx")
    assert not res.validated
    assert res.failure_reason == "login_or_paywall"
    assert res.access_status == "requires_institution"


def test_captcha_page_detected(tmp_path):
    html = b"<html><body>Please verify you are human. reCAPTCHA challenge.</body></html>"
    p = _write(tmp_path, "x.pdf", html)
    res = validate_file(p, declared_type="pdf")
    assert not res.validated and res.failure_reason == "captcha"
    assert res.access_status == "requires_authorization"


def test_empty_file(tmp_path):
    p = _write(tmp_path, "x.csv", b"")
    res = validate_file(p, declared_type="csv")
    assert not res.validated and res.failure_reason == "empty_file"


def test_http_error_status():
    res = validate_file("/nonexistent", http_status=403)
    assert not res.validated and res.access_status == "requires_institution"
    res404 = validate_file("/nonexistent", http_status=404)
    assert res404.access_status == "not_found"


def test_corrupt_zip(tmp_path):
    p = _write(tmp_path, "bad.zip", b"PK\x03\x04corrupt-not-a-real-zip")
    res = validate_file(p, declared_type="zip")
    assert not res.validated and res.detected_type == "zip"


def test_validate_asset_updates_fields(tmp_path):
    p = _write(tmp_path, "a.pdf", b"%PDF-1.4\n%%EOF")
    asset = ResearchAsset(asset_id="a", parent_article_id="art", local_path=str(p),
                          file_type="pdf", access_status="unknown")
    validate_asset(asset)
    assert asset.validated is True
    assert asset.access_status == "open"
    assert asset.checksum


def test_validate_asset_marks_block_page(tmp_path):
    p = _write(tmp_path, "mmc1.xlsx", b"<html><body>log in to subscribe</body></html>")
    asset = ResearchAsset(asset_id="a", parent_article_id="art", local_path=str(p),
                          file_type="xlsx", access_status="open")
    validate_asset(asset)
    assert asset.validated is False
    assert asset.access_status == "requires_institution"


def test_sniff_and_block_helpers():
    assert sniff_magic(b"%PDF-1.7") == "pdf"
    assert sniff_magic(b"PK\x03\x04") == "zip"
    assert sniff_magic(b"<!doctype html>") == "html"
    assert detect_block_page(b"plain text") is None
    assert detect_block_page(b"<html>recaptcha</html>") == "captcha"


def test_accession_asset_left_untouched():
    asset = ResearchAsset(asset_id="a", parent_article_id="art", accession="GSE1",
                          access_status="open")
    validate_asset(asset)
    assert asset.validated is None  # nothing to validate (no local bytes)


def test_epmc_error_xml_is_rejected(tmp_path):
    # EPMC returns a tiny XML errorBean for non-OA articles where a zip was expected.
    err = (b'<?xml version="1.0" encoding="UTF-8"?><errorBean><errCode>0</errCode>'
           b'<errMsg>Article with id PMC9908437 is not open access one</errMsg></errorBean>')
    res = validate_file(_write(tmp_path, "supplementaryFiles", err))
    assert not res.validated and res.failure_reason == "error_response"


def test_real_jats_xml_still_valid(tmp_path):
    xml = b'<?xml version="1.0"?><article><front><article-meta/></front></article>' + b" " * 3000
    res = validate_file(_write(tmp_path, "fullTextXML", xml))
    assert res.validated
