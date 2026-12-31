import tarfile
import zipfile

from retrieval_agent.parsers import html as html_parser
from retrieval_agent.parsers import pdf as pdf_parser
from retrieval_agent.parsers import xlsx as xlsx_parser
from retrieval_agent.parsers import zip as zip_parser


def test_pdf_sniff(fixtures_dir):
    assert pdf_parser.is_pdf(fixtures_dir / "sample.pdf")
    assert pdf_parser.is_pdf("anything", mime="application/pdf")


def test_unpack_zip(tmp_path):
    z = tmp_path / "b.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("a.txt", "A")
        zf.writestr("sub/b.csv", "1,2,3")
    out = tmp_path / "out"
    members = zip_parser.unpack(z, out)
    names = sorted(p.name for p in members)
    assert names == ["a.txt", "b.csv"]
    assert (out / "a.txt").read_text() == "A"


def test_unpack_tar(tmp_path):
    payload = tmp_path / "x.txt"
    payload.write_text("hi")
    t = tmp_path / "b.tar"
    with tarfile.open(t, "w") as tf:
        tf.add(payload, arcname="x.txt")
    members = zip_parser.unpack(t, tmp_path / "outtar")
    assert [p.name for p in members] == ["x.txt"]


def test_unpack_rejects_path_traversal(tmp_path):
    z = tmp_path / "evil.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("../escape.txt", "nope")
        zf.writestr("ok.txt", "yes")
    out = tmp_path / "dest"
    members = zip_parser.unpack(z, out)
    assert [p.name for p in members] == ["ok.txt"]
    assert not (tmp_path / "escape.txt").exists()


def test_xlsx_sheet_names(tmp_path):
    x = tmp_path / "t.xlsx"
    with zipfile.ZipFile(x, "w") as zf:
        zf.writestr("xl/workbook.xml",
                    '<workbook><sheets><sheet name="Data"/><sheet name="Meta"/></sheets></workbook>')
    assert xlsx_parser.is_xlsx(x)
    assert xlsx_parser.sheet_names(x) == ["Data", "Meta"]


def test_html_supplement_links():
    html = """
    <a href="/static/paper.pdf">Full PDF</a>
    <a href="https://e.com/supp/table_s1.xlsx">Supplementary Table 1</a>
    <a href="/about">About</a>
    """
    links = html_parser.extract_supplement_links(html, base_url="https://e.com")
    urls = {l["url"] for l in links}
    assert "https://e.com/static/paper.pdf" in urls
    assert "https://e.com/supp/table_s1.xlsx" in urls
    assert "https://e.com/about" not in urls
