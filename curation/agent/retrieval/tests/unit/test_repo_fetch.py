"""RepositoryFetcher: Zenodo deposit -> concrete, downloaded, validated file assets."""

from __future__ import annotations

import hashlib

from retrieval_agent.assets.repo_fetch import RepositoryFetcher, _zenodo_record_id
from retrieval_agent.assets.models import ResearchAsset


class _FakeLog:
    def log(self, **kw):  # pragma: no cover - trivial
        pass


class _FakeHttp:
    """Returns a canned Zenodo record and writes real bytes on download."""

    def __init__(self, record, *, fail=False):
        self._record = record
        self._fail = fail
        self.downloaded = []

    def get_json(self, url, *, namespace="http", **kw):
        return self._record, False

    def download(self, url, dest):
        self.downloaded.append(url)
        if self._fail:
            return {"ok": False, "failure_reason": "http_404"}
        dest.parent.mkdir(parents=True, exist_ok=True)
        data = b"gene,lfc\nFOXP3,-1.2\nIL2RA,0.8\n"
        dest.write_bytes(data)
        return {"ok": True, "local_path": str(dest), "file_size": len(data),
                "sha256": hashlib.sha256(data).hexdigest(), "http_status": 200}


_RECORD = {"files": [
    {"key": "screen_results.csv", "size": 30,
     "links": {"self": "https://zenodo.org/api/records/7062819/files/screen_results.csv/content"}},
    {"key": "counts.h5ad",
     "links": {"download": "https://zenodo.org/api/records/7062819/files/counts.h5ad"}},
]}


def _deposit_asset():
    return ResearchAsset(asset_id="asset_z", parent_article_id="article_1",
                         asset_type="processed_data_repo", accession="zenodo.7062819",
                         url="https://doi.org/10.5281/zenodo.7062819", source="accession_miner")


def test_zenodo_record_id_from_accession_and_url():
    assert _zenodo_record_id(_deposit_asset()) == "7062819"
    a = ResearchAsset(asset_id="x", parent_article_id="a",
                      url="https://zenodo.org/records/7063644")
    assert _zenodo_record_id(a) == "7063644"
    assert _zenodo_record_id(ResearchAsset(asset_id="x", parent_article_id="a",
                                           url="https://example.com/foo")) is None


def test_expand_downloads_and_validates(cfg, tmp_path):
    rf = RepositoryFetcher(cfg, _FakeHttp(_RECORD), _FakeLog(), tmp_path)
    out = rf.expand("study_1", [_deposit_asset()])
    assert len(out) == 2
    by_name = {a.label: a for a in out}
    csv_asset = by_name["screen_results.csv"]
    assert csv_asset.source == "zenodo"
    assert csv_asset.asset_type == "source_data"        # .csv -> source_data
    assert csv_asset.validated is True                   # bytes downloaded + parseable
    assert csv_asset.local_path and csv_asset.checksum
    assert csv_asset.accession == "zenodo.7062819"
    assert by_name["counts.h5ad"].asset_type == "sc_count_matrix"  # .h5ad -> sc matrix


def test_expand_disabled_is_noop(cfg, tmp_path):
    rf = RepositoryFetcher(cfg, _FakeHttp(_RECORD), _FakeLog(), tmp_path)
    rf.enabled = False
    assert rf.expand("study_1", [_deposit_asset()]) == []


def test_non_zenodo_assets_ignored(cfg, tmp_path):
    rf = RepositoryFetcher(cfg, _FakeHttp(_RECORD), _FakeLog(), tmp_path)
    other = ResearchAsset(asset_id="x", parent_article_id="a", url="https://github.com/org/repo",
                          asset_type="code_repository", source="accession_miner")
    assert rf.expand("study_1", [other]) == []


def test_oversized_file_recorded_as_pointer_not_downloaded(cfg, tmp_path):
    big = {"files": [{"key": "raw_data.tar.gz", "size": 44_000_000_000,
                      "links": {"self": "https://zenodo.org/api/records/7063644/files/raw.tar.gz"}}]}
    http = _FakeHttp(big)
    rf = RepositoryFetcher(cfg, http, _FakeLog(), tmp_path)
    out = rf.expand("study_1", [_deposit_asset()])
    assert len(out) == 1
    a = out[0]
    assert a.url and a.size_bytes == 44_000_000_000   # concrete, downloadable pointer recorded
    assert a.local_path is None                        # but not pulled
    assert "max_file_bytes" in (a.failure_reason or "")
    assert http.downloaded == []                       # no download attempted


def test_download_failure_recorded_not_raised(cfg, tmp_path):
    rf = RepositoryFetcher(cfg, _FakeHttp(_RECORD, fail=True), _FakeLog(), tmp_path)
    out = rf.expand("study_1", [_deposit_asset()])
    assert len(out) == 2
    assert all(a.validated is False and a.failure_reason for a in out)
    assert all(a.local_path is None for a in out)
