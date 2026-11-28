"""GEO Series -> per-sample expansion: inventory (list) and full (download) modes."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from retrieval_agent.assets.geo_expand import GEOSeriesExpander, _ftp_to_https

# One bulk targ=gsm SOFT response: two samples with files, one with NONE (raw reads in SRA).
_BULK_SOFT = (
    "^SAMPLE = GSM5819657\n!Sample_supplementary_file_1 = "
    "ftp://ftp.ncbi.nlm.nih.gov/geo/samples/GSM5819nnn/GSM5819657/suppl/GSM5819657_HTO_counts.csv.gz\n"
    "^SAMPLE = GSM5819658\n!Sample_supplementary_file_1 = "
    "ftp://ftp.ncbi.nlm.nih.gov/geo/samples/GSM5819nnn/GSM5819658/suppl/GSM5819658_ADT_counts.csv.gz\n"
    "^SAMPLE = GSM5819650\n!Sample_supplementary_file_1 = NONE\n")


class _FakeHttp:
    def __init__(self):
        self.dl_calls = []
        self.get_calls = []

    def get_text(self, url, *, params=None, namespace=None, **kw):
        self.get_calls.append((params or {}).get("targ"))
        if (params or {}).get("acc") == "GSE193736" and (params or {}).get("targ") == "gsm":
            return _BULK_SOFT, False
        return "", False

    def download(self, url, dest, headers=None):
        self.dl_calls.append(url)
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        Path(dest).write_bytes(b"col1,col2\n1,2\n")
        return {"ok": True, "local_path": str(dest), "file_size": 14, "sha256": "x",
                "mime_type": "text/csv"}


def _cfg(tmp_path, mode):
    return SimpleNamespace(
        extraction={"assets": {"geo_expand": {"enabled": True, "mode": mode}}},
        outputs_dir=tmp_path)


_LOG = SimpleNamespace(log=lambda **k: None)


def test_ftp_to_https():
    assert _ftp_to_https("ftp://ftp.ncbi.nlm.nih.gov/geo/x").startswith("https://ftp.ncbi")


def test_inventory_lists_samples_without_downloading(tmp_path):
    http = _FakeHttp()
    ex = GEOSeriesExpander(_cfg(tmp_path, "inventory"), http, _LOG)
    assets = [SimpleNamespace(accession="GSE193736", url=None, label=None)]
    out = ex.expand("s1", "s1", assets, ["GSE193736"])
    assert len(out) == 2                                   # the NONE sample contributes nothing
    assert all(a.local_path is None for a in out)          # inventory => pointers only
    assert http.dl_calls == []                             # nothing downloaded
    assert http.get_calls.count("gsm") == 1                # ONE bulk request, not per-sample
    assert all(a.source == "geo" and a.url.startswith("https://ftp.ncbi") for a in out)
    assert {a.accession for a in out} == {"GSM5819657", "GSM5819658"}


def test_full_mode_downloads(tmp_path):
    http = _FakeHttp()
    ex = GEOSeriesExpander(_cfg(tmp_path, "full"), http, _LOG)
    out = ex.expand("s1", "s1", [SimpleNamespace(accession="GSE193736", url=None, label=None)], [])
    assert len(http.dl_calls) == 2
    assert all(a.local_path for a in out) and all(a.validated for a in out)


def test_disabled_or_no_series(tmp_path):
    ex = GEOSeriesExpander(_cfg(tmp_path, "inventory"), _FakeHttp(), _LOG)
    assert ex.expand("s1", "s1", [SimpleNamespace(accession=None, url=None, label=None)], []) == []
    off = GEOSeriesExpander(SimpleNamespace(
        extraction={"assets": {"geo_expand": {"enabled": False}}}, outputs_dir=tmp_path),
        _FakeHttp(), _LOG)
    assert off.expand("s1", "s1", [SimpleNamespace(accession="GSE1", url=None, label=None)], []) == []
