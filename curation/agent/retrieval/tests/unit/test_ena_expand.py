"""ENA/SRA expansion: per-run FASTQ via the filereport endpoint (inventory + full)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from retrieval_agent.assets.ena_expand import ENAExpander, _https

_TSV = ("run_accession\tfastq_ftp\tfastq_bytes\tsample_title\tsample_accession\n"
        "SRR17582230\tftp.sra.ebi.ac.uk/v/SRR17582230_1.fastq.gz;ftp.sra.ebi.ac.uk/v/SRR17582230_2.fastq.gz"
        "\t5468453788;6105595352\tS1\tSAMN1\n"
        "SRR17582231\tftp.sra.ebi.ac.uk/v/SRR17582231_1.fastq.gz\t5028566272\tS2\tSAMN2\n")


class _FakeHttp:
    def __init__(self):
        self.dl_calls = []

    def get_text(self, url, *, params=None, namespace=None, **kw):
        if "filereport" in url and (params or {}).get("accession") == "PRJNA797432":
            return _TSV, False
        return "", False

    def download(self, url, dest, headers=None):
        self.dl_calls.append(url)
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        Path(dest).write_bytes(b"@read\nACGT\n+\n!!!!\n")
        return {"ok": True, "local_path": str(dest), "file_size": 18, "sha256": "x"}


def _cfg(tmp_path, mode, **extra):
    return SimpleNamespace(
        extraction={"assets": {"ena_expand": {"enabled": True, "mode": mode, **extra}}},
        outputs_dir=tmp_path)


_LOG = SimpleNamespace(log=lambda **k: None)


def test_https_normalizes_bare_and_ftp():
    assert _https("ftp.sra.ebi.ac.uk/x").startswith("https://ftp.sra")
    assert _https("ftp://ftp.sra.ebi.ac.uk/x").startswith("https://ftp.sra")


def test_inventory_lists_runs_with_sizes(tmp_path):
    http = _FakeHttp()
    ex = ENAExpander(_cfg(tmp_path, "inventory"), http, _LOG)
    out = ex.expand("s1", "s1", [SimpleNamespace(accession="PRJNA797432", url=None, label=None)], [])
    assert len(out) == 3                              # 2 fastq for run1 + 1 for run2
    assert all(a.local_path is None for a in out) and http.dl_calls == []
    assert out[0].size_bytes == 5468453788 and out[0].url.startswith("https://ftp.sra")
    assert {a.accession for a in out} == {"SRR17582230", "SRR17582231"}


def test_full_mode_skips_oversized(tmp_path):
    # 1 GB cap => all the multi-GB FASTQ stay pointers (size known from the report).
    http = _FakeHttp()
    ex = ENAExpander(_cfg(tmp_path, "full", max_file_bytes=1_000_000_000), http, _LOG)
    out = ex.expand("s1", "s1", [SimpleNamespace(accession="PRJNA797432", url=None, label=None)], [])
    assert http.dl_calls == []                       # all over the cap -> not downloaded
    assert all(a.local_path is None and "not_kept" in (a.failure_reason or "") for a in out)


def test_no_sra_accession(tmp_path):
    ex = ENAExpander(_cfg(tmp_path, "inventory"), _FakeHttp(), _LOG)
    assert ex.expand("s1", "s1", [SimpleNamespace(accession="GSE1", url=None, label=None)], []) == []
