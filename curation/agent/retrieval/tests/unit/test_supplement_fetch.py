"""URL-only supplements: counted as gaps (completeness) + actually downloaded (supplement_fetch)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from retrieval_agent.assets.completeness import _fetched_signatures
from retrieval_agent.assets.models import ResearchAsset
from retrieval_agent.assets.supplement_fetch import SupplementFetcher


def _asset(atype, *, url=None, local=None, validated=None, accession=None, label="x"):
    return ResearchAsset(asset_id=f"a_{atype}_{label}", parent_article_id="art",
                         label=label, asset_type=atype, url=url, local_path=local,
                         validated=validated, accession=accession)


def test_url_only_supplement_is_not_counted_as_present():
    # A supplement with only a URL must NOT satisfy completeness (we need the bytes).
    labels, types = _fetched_signatures([_asset("supplement", url="https://x/s1.xlsx", label="Data S1")])
    assert "supplement" not in types
    # But once validated on disk it does count.
    labels2, types2 = _fetched_signatures(
        [_asset("supplement", url="https://x/s1.xlsx", local="/tmp/s1.xlsx", validated=True,
                label="Data S1")])
    assert "supplement" in types2


def test_accession_pointer_still_counts_as_present():
    # Pointer roles (an accession IS the deliverable) keep counting on URL/accession alone.
    _, types = _fetched_signatures([_asset("raw_data_accession", accession="PRJNA1", label="p")])
    assert "raw_data_accession" in types


class _FakeHttp:
    def __init__(self, *, size=None, ok=True):
        self._size = size
        self._ok = ok
        self.downloaded = []

    def head(self, url):
        return {"status": 200, "content_length": self._size, "content_type": "application/octet-stream"}

    def download(self, url, dest, headers=None):
        self.downloaded.append(url)
        if not self._ok:
            return {"ok": False, "failure_reason": "http_403"}
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        Path(dest).write_bytes(b"PK\x03\x04data")
        return {"ok": True, "local_path": str(dest), "file_size": 7, "sha256": "deadbeef"}


def _cfg(tmp_path, **opts):
    return SimpleNamespace(extraction={"assets": {"supplement_fetch": {"enabled": True, **opts}}},
                           outputs_dir=tmp_path)


def test_supplement_fetcher_downloads_url_only_assets(tmp_path):
    http = _FakeHttp()
    sf = SupplementFetcher(_cfg(tmp_path), http, SimpleNamespace(log=lambda **k: None),
                           tmp_path / "raw")
    a = _asset("source_data", url="https://x/NIHMS-supplement-Data_File_S1.xlsx", label="Data S1")
    skip = _asset("raw_data_accession", url="https://x/run", label="acc")   # not a byte-valued role
    out = sf.fetch("study_x", [a, skip])
    assert out == [a] and a.local_path and a.checksum == "deadbeef"
    assert http.downloaded == ["https://x/NIHMS-supplement-Data_File_S1.xlsx"]


def test_supplement_fetcher_skips_oversized(tmp_path):
    http = _FakeHttp(size=999_999_999)
    sf = SupplementFetcher(_cfg(tmp_path, max_file_bytes=1000), http,
                           SimpleNamespace(log=lambda **k: None), tmp_path / "raw")
    a = _asset("supplement", url="https://x/huge.zip", label="huge")
    sf.fetch("study_x", [a])
    assert a.local_path is None and "not_downloaded" in (a.failure_reason or "")
    assert http.downloaded == []                                   # never attempted the body


def test_supplement_fetcher_records_failure_for_gated(tmp_path):
    http = _FakeHttp(ok=False)
    sf = SupplementFetcher(_cfg(tmp_path), http, SimpleNamespace(log=lambda **k: None),
                           tmp_path / "raw")
    a = _asset("supplement", url="https://paywall/s1.pdf", label="s1")
    sf.fetch("study_x", [a])
    assert a.local_path is None and a.failure_reason == "http_403"  # stays a gap for the planner
