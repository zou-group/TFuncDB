from retrieval_agent.checksums import (
    artifact_id_for,
    classify_accession,
    file_id_for,
    make_artifact,
    normalize_url,
    sha256_bytes,
    sha256_file,
    study_id_for,
)


def test_study_id_is_deterministic_and_prefixed():
    a = study_id_for("10.1016/j.cell.2018.10.024")
    b = study_id_for("10.1016/J.CELL.2018.10.024")  # case-insensitive
    assert a == b
    assert a.startswith("study_") and len(a) == len("study_") + 12


def test_artifact_id_changes_with_inputs():
    base = artifact_id_for("study_x", "pdf", "https://e.com/a.pdf", "PDF")
    assert base.startswith("artifact_") and len(base) == len("artifact_") + 12
    assert base != artifact_id_for("study_x", "pdf", "https://e.com/b.pdf", "PDF")
    assert base != artifact_id_for("study_y", "pdf", "https://e.com/a.pdf", "PDF")


def test_file_id_from_sha256():
    sha = sha256_bytes(b"hello")
    fid = file_id_for(sha)
    assert fid == "file_" + sha[:16]


def test_sha256_file(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"hello")
    assert sha256_file(p) == sha256_bytes(b"hello")


def test_normalize_url():
    assert normalize_url("HTTPS://Example.com/Path/") == "https://example.com/Path"
    assert normalize_url("https://e.com/a#frag") == "https://e.com/a"
    # NCBI ftp normalized to https mirror.
    assert normalize_url("ftp://ftp.ncbi.nlm.nih.gov/geo/x").startswith("https://ftp.ncbi.nlm.nih.gov")
    # Query strings (which carry GEO accession) are preserved.
    assert "acc=GSE1" in normalize_url("https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE1")
    assert normalize_url(None) is None


def test_classify_accession():
    assert classify_accession("GSE119450") == "geo"
    assert classify_accession("PRJNA123456") == "bioproject"
    assert classify_accession("SAMN01234567") == "biosample"
    assert classify_accession("SRR1234567") == "sra"
    assert classify_accession("not-an-accession") is None


def test_make_artifact_deterministic_id():
    a1 = make_artifact(study_id="study_x", kind="pdf", source_adapter="t",
                       url="https://e.com/a.pdf/", label="PDF")
    a2 = make_artifact(study_id="study_x", kind="pdf", source_adapter="t",
                       url="https://e.com/a.pdf", label="PDF")
    assert a1.artifact_id == a2.artifact_id  # trailing slash normalized away
    assert a1.normalized_url == "https://e.com/a.pdf"
    assert a1.fetchable is True
