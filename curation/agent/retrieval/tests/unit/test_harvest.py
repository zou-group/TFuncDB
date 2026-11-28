"""Tests for the generic landing-page harvester."""

from __future__ import annotations

from retrieval_agent.assets.harvest import LandingPageHarvester, render_with_headless

HTML = """
<html><head>
  <meta name="citation_pdf_url" content="https://www.cell.com/article/abc.pdf">
  <meta name="citation_doi" content="10.1016/j.cell.2018.10.024">
  <link rel="alternate" type="application/pdf" href="/full.pdf">
  <script type="application/ld+json">
    {"@type":"ScholarlyArticle","encoding":[{"contentUrl":"https://x/mmc1.xlsx","name":"Table S1"}]}
  </script>
  <script id="__NEXT_DATA__" type="application/json">
    {"props":{"supplements":[{"href":"https://x/source_data_fig3.zip"}]}}
  </script>
</head>
<body>
  <a href="/suppl/mmc2.csv">Supplementary Table 2</a>
  <a href="/article/full">Read more</a>
</body></html>
"""


def test_harvest_meta_pdf():
    assets = LandingPageHarvester().harvest(HTML, "article_1",
                                            base_url="https://www.cell.com/x/")
    pdfs = [a for a in assets if a.file_type == "pdf"]
    assert any("abc.pdf" in a.url for a in pdfs)
    assert all(a.source == "landing_harvest" for a in assets)


def test_harvest_ldjson_and_next_data():
    assets = LandingPageHarvester().harvest(HTML, "article_1", base_url="https://x/")
    urls = {a.url for a in assets}
    assert "https://x/mmc1.xlsx" in urls
    assert "https://x/source_data_fig3.zip" in urls
    sd = next(a for a in assets if a.url.endswith("source_data_fig3.zip"))
    assert sd.asset_type == "source_data"


def test_harvest_anchor_supplements():
    assets = LandingPageHarvester().harvest(HTML, "article_1", base_url="https://www.cell.com/x/")
    csv = next(a for a in assets if a.url.endswith("mmc2.csv"))
    assert csv.asset_type == "source_data"
    assert csv.label == "Supplementary Table 2"
    # The non-supplement "Read more" anchor is ignored.
    assert not any(a.url.endswith("/article/full") for a in assets)


def test_harvest_empty_html():
    assert LandingPageHarvester().harvest("", "a") == []


def test_headless_disabled_returns_none():
    assert render_with_headless("https://x", enabled=False) is None
