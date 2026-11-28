from retrieval_agent.file_normalization import annotate, filename_from_url, infer_type
from retrieval_agent.models import FetchedFile


def test_infer_type_by_extension():
    assert infer_type("table_s1.xlsx", None) == "xlsx"
    assert infer_type("data.csv", None) == "csv"
    assert infer_type("paper.pdf", None) == "pdf"
    assert infer_type("GSE1_RAW.tar", None) == "tar"
    assert infer_type("archive.tar.gz", None) == "tar.gz"


def test_infer_type_by_mime_when_no_extension():
    assert infer_type("noext", "application/pdf") == "pdf"
    assert infer_type("noext", "text/csv; charset=utf-8") == "csv"
    assert infer_type("noext", "application/octet-stream") == "binary"


def test_filename_from_url():
    assert filename_from_url("https://e.com/path/file.pdf?x=1", "fb") == "file.pdf"
    assert filename_from_url("https://e.com/", "fallback.bin") == "fallback.bin"
    assert filename_from_url(None, "fb.bin") == "fb.bin"


def test_annotate_detects_archive(tmp_path):
    import zipfile

    z = tmp_path / "bundle.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("inner.txt", "hi")
    f = FetchedFile(artifact_id="artifact_x", file_id="file_y", fetch_status="fetched",
                    local_path=str(z), mime_type="application/zip")
    annotate(f, source_url="https://e.com/bundle.zip")
    assert f.normalized_filename == "bundle.zip"
    assert f.is_archive is True
    assert f.inferred_type == "zip"


def test_annotate_detects_xlsx(tmp_path):
    import zipfile

    x = tmp_path / "table.xlsx"
    with zipfile.ZipFile(x, "w") as zf:
        zf.writestr("xl/workbook.xml", '<workbook><sheets><sheet name="S1"/></sheets></workbook>')
    f = FetchedFile(artifact_id="a", file_id="f", fetch_status="fetched", local_path=str(x))
    annotate(f, source_url="https://e.com/table.xlsx")
    assert f.inferred_type == "xlsx"
