"""Publisher figure image + caption extraction (Nature DOM), and caption injection."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from retrieval_agent.assets.agent_document import build_agent_document
from retrieval_agent.assets.figure_fetch import FigureFetcher, extract_figures

_DOI = "10.1038/s41586-022-04494-7"
_BASE = "//media.springernature.com/{res}/springer-static/image/art%3A10.1038%2Fs41586-022-04494-7/MediaObjects/41586_2022_4494_Fig{n}_HTML.png"
# High-res (lw1200) in a JSON blob; lw685 inside <figure>; a related-article thumbnail to exclude.
_HTML = f"""
<script>{{"image":"https:{_BASE.format(res='lw1200', n=1)}"}}</script>
<figure>
  <picture>
    <source srcset="{_BASE.format(res='lw685', n=1)}?as=webp">
    <img aria-describedby="figure-1-desc" src="{_BASE.format(res='lw685', n=1)}">
  </picture>
  <figcaption><b id="Fig1" class="c-article-section__figure-caption" data-test="figure-caption-text">Fig. 1: A genome-scale screen.</b></figcaption>
  <div class="c-article-section__figure-description" data-test="bottom-caption" id="figure-1-desc"><p><b>a</b>, Overview of the pooled screen across donors and conditions.</p></div>
</figure>
<img src="//media.springernature.com/w215h120/springer-static/image/art%3A10.1038%2Fs41590-023-01477-2/MediaObjects/41590_2023_1477_Fig1_HTML.png">
"""


class _FakeHttp:
    def download(self, url, dest, headers=None):
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        Path(dest).write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 50)
        return {"ok": True, "local_path": str(dest), "file_size": 58, "sha256": "x"}


def _cfg(tmp_path):
    return SimpleNamespace(extraction={"assets": {"figure_fetch": {"enabled": True}}},
                           outputs_dir=tmp_path)


def test_extract_picks_highres_and_full_caption_excludes_related():
    figs = extract_figures(_HTML, _DOI)
    assert len(figs) == 1                                   # related-article thumbnail excluded
    f = figs[0]
    assert f["label"] == "Figure 1"
    assert "lw1200" in f["url"] and f["url"].startswith("https://")   # highest variant, abs URL
    assert "genome-scale screen" in f["caption"] and "across donors" in f["caption"]  # title+desc


def test_fetcher_downloads_and_collects_captions(tmp_path):
    ff = FigureFetcher(_cfg(tmp_path), _FakeHttp(), SimpleNamespace(log=lambda **k: None),
                       tmp_path / "raw")
    out = ff.fetch("s1", "s1", _HTML, doi=_DOI)
    assert len(out) == 1 and out[0].asset_type == "figure" and out[0].local_path
    assert "across donors" in ff.captions["Figure 1"]


def test_publisher_captions_replace_truncated_docling_captions():
    md = "## Title\n\nintro\n\nFig. 1. Overview.\n"          # Docling: truncated Fig 1 caption
    caps = {"Figure 1": "Fig. 1: A genome-scale screen. a, Overview across donors and conditions."}
    doc = build_agent_document("s1", manuscript_markdown=md, figure_captions=caps)
    f1 = [f for f in doc.figures if "1" in f.get("label", "") or "Fig. 1" in f.get("caption", "")]
    assert f1 and "across donors and conditions" in f1[0]["caption"]
