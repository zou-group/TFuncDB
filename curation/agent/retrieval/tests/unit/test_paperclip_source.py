"""Paperclip source: figures download as real bytes, supplements become pointers, graceful skip."""

from __future__ import annotations

from types import SimpleNamespace

from retrieval_agent.assets.paperclip_source import (
    PaperclipSource,
    _dedupe_figures,
    _parse_ls,
)

_JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF" + b"\x00" * 64
_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64

# What `paperclip ls` prints (filenames on one line + a trailing read-only note).
_LS_FIGS = ("nihms-1869253-f0001.gif  nihms-1869253-f0001.jpg  nihms-1869253-f0002.gif  "
            "nihms-1869253-f0002.jpg\n  (read-only — use /.gxl/ for writable storage)\n")
_LS_SUPP = ("NIHMS1869253-supplement-1.pdf  NIHMS1869253-supplement-Data_File_S1.xlsx  "
            "NIHMS1869253-supplement-Data_File_S2.xlsx\n💡 To save: ...\n")


def _cfg(tmp_path, **opts):
    base = {"enabled": True, "binary": "paperclip"}
    base.update(opts)
    return SimpleNamespace(outputs_dir=tmp_path, extraction={"assets": {"paperclip": base}})


def _study():
    return SimpleNamespace(study_id="study_1", pmcid="PMC9939256", doi="10.x/abc")


def _make(tmp_path, responses, **opts):
    """responses: dict keyed by the joined argv tail -> (rc, out, err)."""
    calls = []

    def runner(argv, binary):
        calls.append(argv)
        key = " ".join(argv[1:])  # drop the binary
        rc, out, err = responses.get(key, (1, (b"" if binary else "ERR: not found"), ""))
        return rc, out, err

    src = PaperclipSource(_cfg(tmp_path, **opts), runner=runner)
    return src, calls


def test_parse_ls_skips_notes_and_dedupes():
    got = _parse_ls(_LS_FIGS)
    assert "nihms-1869253-f0001.jpg" in got and "(read-only" not in " ".join(got)


def test_dedupe_figures_prefers_jpg_over_gif():
    out = _dedupe_figures(["a.gif", "a.jpg", "b.gif", "b.jpg"])
    assert out == ["a.jpg", "b.jpg"]


def test_collect_downloads_figures_and_lists_supplements(tmp_path):
    base = "/papers/PMC9939256"
    responses = {
        f"ls {base}": (0, "meta.json content.lines figures/ supplements/", ""),
        f"ls {base}/figures/": (0, _LS_FIGS, ""),
        f"ls {base}/supplements/": (0, _LS_SUPP, ""),
        f"cat {base}/figures/nihms-1869253-f0001.jpg": (0, _JPEG, ""),
        f"cat {base}/figures/nihms-1869253-f0002.jpg": (0, _PNG, ""),
    }
    src, _ = _make(tmp_path, responses)
    assets = src.collect(_study())

    figs = [a for a in assets if a.asset_type == "figure"]
    supps = [a for a in assets if a.asset_type in ("supplement", "source_data")]
    assert len(figs) == 2
    for f in figs:
        assert f.validated is True and f.local_path and f.checksum and f.source == "paperclip"
        assert (tmp_path / "raw" / "study_1" / "paperclip" / "figures").exists()
    # supplements are pointers (bytes gated), typed by extension
    assert len(supps) == 3
    assert {a.asset_type for a in supps} == {"supplement", "source_data"}
    assert all(a.local_path is None and a.access_status == "requires_free_account" for a in supps)


def test_collect_idempotent_reuses_downloaded_figure(tmp_path):
    base = "/papers/PMC9939256"
    responses = {
        f"ls {base}": (0, "figures/", ""),
        f"ls {base}/figures/": (0, "nihms-1869253-f0001.jpg", ""),
        f"cat {base}/figures/nihms-1869253-f0001.jpg": (0, _JPEG, ""),
        f"ls {base}/supplements/": (1, "ERR", ""),
    }
    src, calls = _make(tmp_path, responses)
    src.collect(_study())
    n_cat_first = sum(1 for c in calls if c[1] == "cat")
    src.collect(_study())  # second run: figure already on disk -> no re-download
    n_cat_total = sum(1 for c in calls if c[1] == "cat")
    assert n_cat_first == 1 and n_cat_total == 1


def test_disabled_is_noop(tmp_path):
    src, calls = _make(tmp_path, {}, enabled=False)
    assert src.collect(_study()) == []
    assert calls == []


def test_paper_not_in_corpus_returns_empty(tmp_path):
    # ls of the paper path fails -> resolve via DOI also fails -> nothing.
    src, _ = _make(tmp_path, {"lookup doi 10.x/abc": (0, "No papers found", "")})
    assert src.collect(_study()) == []


def test_non_image_bytes_are_rejected(tmp_path):
    base = "/papers/PMC9939256"
    responses = {
        f"ls {base}": (0, "figures/", ""),
        f"ls {base}/figures/": (0, "nihms-1869253-f0001.jpg", ""),
        f"cat {base}/figures/nihms-1869253-f0001.jpg": (0, b"<html>gated</html>", ""),
        f"ls {base}/supplements/": (1, "ERR", ""),
    }
    src, _ = _make(tmp_path, responses)
    figs = [a for a in src.collect(_study()) if a.asset_type == "figure"]
    assert figs == []  # validator kept the non-image out
