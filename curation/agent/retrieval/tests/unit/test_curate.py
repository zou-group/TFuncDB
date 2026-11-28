"""Curated, categorized, human-named output tree + INDEX.md."""

from __future__ import annotations

import os
from types import SimpleNamespace

from retrieval_agent.assets.curate import build_curated_tree


def _asset(path, atype, label=None, url=None, size=None, source="x"):
    return SimpleNamespace(local_path=str(path), asset_type=atype, label=label, title=None,
                           url=url, size_bytes=size, source=source)


def _mkfile(d, name, data=b"x"):
    p = d / name
    p.write_bytes(data)
    return p


def _study():
    return SimpleNamespace(study_id="study_x", title="A screen", doi="10.1/x")


def test_unpacked_supplement_members_collapse_but_real_deliverables_kept(tmp_path):
    raw = tmp_path / "raw"
    (raw / "art_unpacked").mkdir(parents=True)
    archive = _mkfile(raw, "mmc2.zip", b"PK\x03\x04zip")
    motif = _mkfile(raw / "art_unpacked", "motif1.motif", b"m")            # analysis intermediate
    csv = _mkfile(raw / "art_unpacked", "mara_signal.csv", b"a,b\n1,2\n")  # analysis intermediate
    fig = _mkfile(raw / "art_unpacked", "gr1.jpg", b"\xff\xd8\xff" + b"0" * 9000)  # real figure
    geo = _mkfile(raw / "art_unpacked", "GSM999_sample.CEL.gz", b"data")    # data member -> keep
    manifest = SimpleNamespace(
        status="partial",
        assets=[
            _asset(archive, "supplement", label="Data S2", url="https://x/mmc2.zip"),
            _asset(motif, "supplement", label="motif1.motif"),
            _asset(csv, "source_data", label="mara_signal.csv"),
            _asset(fig, "figure", label="gr1.jpg"),
            _asset(geo, "processed_data_accession", label="GSM999"),
        ],
        gaps=[], full_text={},
    )
    out = tmp_path / "curated" / "study_x"
    build_curated_tree(_study(), manifest, [], snippet_dir=tmp_path, out_dir=out, link_mode="copy")
    supp = os.listdir(out / "2_supplemental_materials")
    assert any("mmc2.zip" in n for n in supp)                       # the archive itself is kept
    assert not any("motif1" in n for n in supp)                     # supplement member collapsed
    assert not any("mara_signal" in n for n in supp)                # source_data member collapsed
    assert any("gr1" in n for n in os.listdir(out / "4_figures"))   # real figure member kept
    assert any("GSM999" in n for n in os.listdir(out / "3_data"))   # data member preserved
    assert "unpacked from supplemental archive" in (out / "INDEX.md").read_text()


def test_build_curated_tree_sorts_and_names(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    pdf = _mkfile(raw, "artifact_aa__s41586-1.pdf")
    xlsx = _mkfile(raw, "planner_bb__41586_2023_6733_MOESM4_ESM.xlsx")
    fig = _mkfile(raw, "41586_2023_6733_Fig1_HTML.jpg")
    edfig = _mkfile(raw, "41586_2023_6733_Fig8_ESM.jpg")
    tar = _mkfile(raw, "artifact_cc__GSE218372_RAW.tar")

    manifest = SimpleNamespace(
        status="partial",
        assets=[
            _asset(pdf, "article", url="https://nature/x.pdf", size=10),
            _asset(xlsx, "source_data", url="https://nature/MOESM4", size=20),
            _asset(fig, "figure", size=30),
            _asset(edfig, "extended_data", size=40),
            _asset(tar, "processed_data_accession", url="https://geo/GSE218372", size=50),
        ],
        gaps=[SimpleNamespace(severity="high", missing_label="Supplementary Table 9",
                              missing_asset_type=None, detail="not found")],
        full_text={"source": "jats", "markdown_path": str(_mkfile(raw, "study_x.fulltext.md")),
                   "document_path": str(_mkfile(raw, "study_x.document.json"))},
    )
    structured = [SimpleNamespace(status="converted",
                                  table_assets=[{"path": str(_mkfile(raw, "table-1.csv")),
                                                 "filename": "table-1.csv"}],
                                  image_assets=[])]

    out = tmp_path / "curated" / "study_x"
    ptr = build_curated_tree(_study(), manifest, structured, snippet_dir=tmp_path,
                             out_dir=out, link_mode="symlink")

    def names(cat):
        d = out / cat
        return sorted(os.listdir(d)) if d.exists() else []

    full = names("1_full_text")
    assert any("s41586-1.pdf" in n for n in full)
    assert any("fulltext" in n and n.endswith(".md") for n in full)
    supp = names("2_supplemental_materials")
    # Real extension stays at the END (so editors/globs recognize the type); source name in parens.
    assert any(n.startswith("Supplementary file 4") and "MOESM4_ESM" in n and n.endswith(".xlsx")
               for n in supp)
    assert any(n.startswith("Extended Data Fig 8") for n in supp)        # extended_data -> supplemental
    assert any(n.startswith("Figure 1") for n in names("4_figures"))
    assert any("GSE218372_RAW" in n and n.endswith(".tar") for n in names("3_data"))
    assert any(n == "In-text table 1.csv" for n in names("5_tables"))

    # Default hardlinks share the inode with raw/ (open like a real file, no extra disk).
    pdf_link = out / "1_full_text" / [n for n in full if "s41586-1.pdf" in n][0]
    assert os.stat(pdf_link).st_ino == os.stat(pdf).st_ino

    idx = (out / "INDEX.md").read_text()
    assert "# Curated files" in idx and "GSE218372_RAW.tar" in idx
    assert "Missing / gaps (1)" in idx and "Supplementary Table 9" in idx
    assert ptr["counts"]["2_supplemental_materials"] == 2


def test_geo_sample_files_go_to_data_not_supplement(tmp_path):
    raw = tmp_path / "raw"; raw.mkdir()
    gsm = _mkfile(raw, "GSM6693116_S1_sgNTC.tar.gz", b"data")
    manifest = SimpleNamespace(status="partial", gaps=[], full_text=None,
                               assets=[_asset(gsm, "supplement", size=4)])  # mislabeled upstream
    out = tmp_path / "curated" / "study_x"
    build_curated_tree(_study(), manifest, [], snippet_dir=tmp_path, out_dir=out)
    assert (out / "3_data").exists() and os.listdir(out / "3_data")
    assert not (out / "2_supplemental_materials").exists()


def test_icon_figures_filtered_by_size(tmp_path):
    raw = tmp_path / "raw"; raw.mkdir()
    icon = _mkfile(raw, "icon.png", b"x" * 600)            # tiny -> dropped
    real = _mkfile(raw, "real.png", b"x" * 50000)          # real figure -> kept
    manifest = SimpleNamespace(status="partial", gaps=[], full_text=None, assets=[])
    structured = [SimpleNamespace(status="converted", table_assets=[], image_assets=[
        {"path": str(icon), "filename": "icon.png"}, {"path": str(real), "filename": "real.png"}])]
    out = tmp_path / "curated" / "study_x"
    build_curated_tree(_study(), manifest, structured, snippet_dir=tmp_path, out_dir=out,
                       figure_min_bytes=8000)
    figs = os.listdir(out / "4_figures")
    assert len(figs) == 1 and figs[0] == "Extracted figure 1.png"


def test_gif_jpg_variant_dedup_keeps_largest(tmp_path):
    raw = tmp_path / "raw"; raw.mkdir()
    gif = _mkfile(raw, "41586_2023_6733_Fig10_ESM.gif", b"x" * 5000)    # thumbnail
    jpg = _mkfile(raw, "41586_2023_6733_Fig10_ESM.jpg", b"x" * 120000)  # full-res
    manifest = SimpleNamespace(status="partial", gaps=[], full_text=None, assets=[
        _asset(gif, "extended_data", size=5000), _asset(jpg, "extended_data", size=120000)])
    out = tmp_path / "curated" / "study_x"
    build_curated_tree(_study(), manifest, [], snippet_dir=tmp_path, out_dir=out)
    supp = os.listdir(out / "2_supplemental_materials")
    assert supp == ["Extended Data Fig 10 (41586_2023_6733_Fig10_ESM).jpg"]   # gif dropped


def test_index_has_data_availability(tmp_path):
    raw = tmp_path / "raw"; raw.mkdir()
    f = _mkfile(raw, "GSE216800_RAW.tar", b"d")
    da = SimpleNamespace(accession_ids=["GSE216800", "GSE156728"])
    manifest = SimpleNamespace(status="partial", gaps=[], full_text=None,
                               data_availability=da, assets=[_asset(f, "processed_data_accession")])
    out = tmp_path / "curated" / "study_x"
    build_curated_tree(_study(), manifest, [], snippet_dir=tmp_path, out_dir=out,
                       data_availability="Data deposited in GEO SuperSeries GSE216800.")
    idx = (out / "INDEX.md").read_text()
    assert "Data availability (from manuscript)" in idx and "GSE216800" in idx


def test_inventory_pointers_listed_not_downloaded(tmp_path):
    raw = tmp_path / "raw"; raw.mkdir()
    have = _mkfile(raw, "GSE193736_RAW.tar", b"d")
    # A GEO inventory pointer: known sample file, no local bytes.
    ptr = SimpleNamespace(local_path=None, asset_type="raw_data_accession",
                          url="https://ftp.ncbi.nlm.nih.gov/geo/samples/x/GSM5819657_HTO_counts.csv.gz",
                          label="GSM5819657_HTO_counts.csv.gz", title=None, size_bytes=None,
                          source="geo", failure_reason="listed (inventory mode; not downloaded)")
    manifest = SimpleNamespace(status="partial", gaps=[], full_text=None,
                               assets=[_asset(have, "processed_data_accession"), ptr])
    out = tmp_path / "curated" / "study_x"
    build_curated_tree(_study(), manifest, [], snippet_dir=tmp_path, out_dir=out)
    # The pointer is NOT a file on disk, but IS in the INDEX under data, listed-not-downloaded.
    assert "GSM5819657_HTO_counts.csv.gz" not in os.listdir(out / "3_data")
    idx = (out / "INDEX.md").read_text()
    assert "Listed (not downloaded)" in idx and "GSM5819657_HTO_counts.csv.gz" in idx


def test_curated_copy_mode_makes_real_files(tmp_path):
    raw = tmp_path / "raw"; raw.mkdir()
    f = _mkfile(raw, "GSE1_RAW.tar", b"data")
    manifest = SimpleNamespace(status="partial",
                               assets=[_asset(f, "processed_data_accession", size=4)],
                               gaps=[], full_text=None)
    out = tmp_path / "curated" / "study_x"
    build_curated_tree(_study(), manifest, [], snippet_dir=tmp_path, out_dir=out, link_mode="copy")
    link = out / "3_data" / os.listdir(out / "3_data")[0]
    assert not link.is_symlink() and link.read_bytes() == b"data"
