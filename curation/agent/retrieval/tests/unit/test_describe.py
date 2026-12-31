"""Human descriptions for fetched files (webpage-style labels)."""

from __future__ import annotations

from types import SimpleNamespace

from retrieval_agent.assets.describe import Describer, pattern_label, strip_artifact_prefix


def test_strip_artifact_prefix():
    assert strip_artifact_prefix("artifact_dd61de0c4336__s41586-023-06733-x.pdf") == "s41586-023-06733-x.pdf"
    assert strip_artifact_prefix("planner_b7a629dc__fullTextXML") == "fullTextXML"
    assert strip_artifact_prefix("GSE218372_RAW.tar") == "GSE218372_RAW.tar"


def test_pattern_label_figures_and_accessions():
    assert pattern_label("41586_2023_6733_Fig8_ESM.jpg") == "Extended Data Fig 8"
    assert pattern_label("41586_2023_6733_Fig1_HTML.gif") == "Figure 1"
    assert pattern_label("GSE218372_RAW.tar") == "GEO GSE218372 raw archive"
    assert pattern_label("fullTextXML") == "Full text (JATS XML)"
    assert pattern_label("41586_2023_6733_MOESM4_ESM.xlsx") == "Supplementary file 4"
    gsm = pattern_label("GSM6693116_S1_sgNTC.tar.gz")
    assert gsm.startswith("GSM6693116") and "S1 sgNTC" in gsm


def test_describer_prefers_descriptive_landing_text():
    html = ('<a href="/static/41586_2023_6733_MOESM4_ESM.xlsx">Supplementary Table 1</a>'
            '<a href="/static/41586_2023_6733_MOESM2_ESM.pdf">Reporting Summary</a>')
    d = Describer(landing_html=html)
    assert d.describe("41586_2023_6733_MOESM4_ESM.xlsx") == "Supplementary Table 1"
    assert d.describe("41586_2023_6733_MOESM2_ESM.pdf") == "Reporting Summary"
    # Falls back to the pattern rule for files not in the landing list.
    assert d.describe("41586_2023_6733_Fig8_ESM.jpg") == "Extended Data Fig 8"


def test_landing_label_strips_download_button_cruft():
    html = '<a href="/static/41586_2022_4494_MOESM2_ESM.pdf">Reporting Summary (download PDF )</a>'
    d = Describer(landing_html=html)
    assert d.describe("41586_2022_4494_MOESM2_ESM.pdf") == "Reporting Summary"


def test_describer_reuses_descriptive_asset_label():
    a = SimpleNamespace(local_path="/x/artifact_ab__foo.xlsx", title=None,
                        label="Supplementary Data 3")
    d = Describer(assets=[a])
    assert d.describe("foo.xlsx") == "Supplementary Data 3"


def test_describer_jats_supplement_captions_win():
    jats = ('<article xmlns:xlink="http://www.w3.org/1999/xlink"><body>'
            '<supplementary-material xlink:href="static/41586_2023_6733_MOESM4_ESM.xlsx">'
            '<caption><p>Source Data Fig. 2</p></caption></supplementary-material>'
            '<supplementary-material xlink:href="41586_2023_6733_MOESM2_ESM.pdf">'
            '<caption><p>Reporting Summary</p></caption></supplementary-material>'
            '<supplementary-material xlink:href="41586_2023_6733_MOESM3_ESM.zip">'
            '<label>Supplementary Tables</label></supplementary-material>'
            '</body></article>')
    d = Describer(jats_xml=jats)
    assert d.describe("41586_2023_6733_MOESM4_ESM.xlsx") == "Source Data Fig. 2"
    assert d.describe("41586_2023_6733_MOESM2_ESM.pdf") == "Reporting Summary"
    assert d.describe("41586_2023_6733_MOESM3_ESM.zip") == "Supplementary Tables"


def test_is_generic():
    d = Describer()
    assert d.is_generic(None) and d.is_generic("Supplementary file 4")
    assert not d.is_generic("Extended Data Fig 8")
