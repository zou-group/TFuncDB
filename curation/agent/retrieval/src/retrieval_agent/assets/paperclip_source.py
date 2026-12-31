"""Paperclip as a retrieval source: a pre-ingested open full-text corpus.

Why this exists: for many papers every *live* open route to the figures and supplements is dead
or walled (the per-article PMC OA tarball was removed by NCBI; the Europe PMC supplement bundle
404s for NIHMS author-manuscripts; the direct PMC files are CAPTCHA-gated; the publisher PDF sits
behind Cloudflare + an institutional subscription). Paperclip side-steps all of that: it ingested
the article from open *bulk* sources (PMC OA / NIHMS) ahead of time and serves the already-extracted
full text + figures + supplement list from its own storage. So where the live waterfall comes up
empty, paperclip can still hand us the figures (real image bytes) and an authoritative supplement
inventory.

This adapter shells out to the ``paperclip`` CLI (the supported interface) through an injectable
runner so it is unit-testable offline. It degrades to ``[]`` whenever paperclip is missing, the
paper is not in the corpus, or any individual file fails — it must never abort the waterfall.

Scope of what we take from paperclip (highest-value, most reliable first):
- **figures** — downloaded as real image bytes via ``paperclip cat`` (the one binary that streams).
- **supplements** — emitted as evidence-backed *pointers* (the filenames are enumerable, but the
  binary bytes are gated behind paperclip's GCS download path in this build, so we record them as
  known-to-exist assets rather than fabricating a local file).
- **full text** — optional (off by default): we usually already have better JATS XML from PMC.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Callable, Optional

from ..checksums import sha256_file
from .models import AssetEvidence, ResearchAsset
from .normalize import asset_id_for, normalize_filename, normalize_label
from .validation import sniff_magic

# A runner takes the CLI args (after the binary) and returns (returncode, stdout_bytes, stderr_text).
Runner = Callable[[list], tuple]

# Image magic bytes we accept for a downloaded figure (paperclip serves jpg/png/gif).
_IMAGE_MAGIC = {"jpg", "jpeg", "png", "gif", "webp", "tiff"}

# Map a supplement's extension to a controlled asset_type.
_SUPP_TYPE = {
    "xlsx": "source_data", "xls": "source_data", "csv": "source_data", "tsv": "source_data",
    "txt": "source_data", "zip": "supplement", "pdf": "supplement", "docx": "supplement",
}


class PaperclipSource:
    """Collect figures + supplement pointers (and optionally full text) from the paperclip corpus."""

    def __init__(self, cfg, log=None, runner: Optional[Runner] = None) -> None:
        opts = ((getattr(cfg, "extraction", {}) or {}).get("assets", {}) or {}).get("paperclip", {}) or {}
        self.enabled = bool(opts.get("enabled", False))
        self.binary = opts.get("binary", "paperclip")
        self.timeout = float(opts.get("timeout_seconds", 120))
        self.max_figures = int(opts.get("max_figures", 30))
        self.include_fulltext = bool(opts.get("include_fulltext", False))
        self.raw_root = Path(cfg.outputs_dir) / "raw"
        self.log = log
        self._run = runner or self._subprocess_runner

    # -- public -------------------------------------------------------------------
    def collect(self, study) -> list[ResearchAsset]:
        """Return paperclip-sourced assets for ``study`` (empty on any failure)."""
        if not self.enabled:
            return []
        paper_id = self._resolve_paper_id(study)
        if not paper_id:
            return []
        base = f"/papers/{paper_id}"
        dest = self.raw_root / study.study_id / "paperclip"
        assets: list[ResearchAsset] = []
        try:
            assets += self._figures(study, paper_id, base, dest / "figures")
        except Exception as exc:  # noqa: BLE001 - never abort the waterfall
            self._log("paperclip_figures_error", study_id=study.study_id, error=str(exc))
        try:
            assets += self._supplements(study, paper_id, base)
        except Exception as exc:  # noqa: BLE001
            self._log("paperclip_supplements_error", study_id=study.study_id, error=str(exc))
        if self.include_fulltext:
            try:
                assets += self._fulltext(study, paper_id, base, dest)
            except Exception as exc:  # noqa: BLE001
                self._log("paperclip_fulltext_error", study_id=study.study_id, error=str(exc))
        if assets:
            self._log("paperclip_collected", study_id=study.study_id, paper_id=paper_id,
                      n_assets=len(assets))
        return assets

    # -- id resolution ------------------------------------------------------------
    def _resolve_paper_id(self, study) -> Optional[str]:
        """Find the paperclip paper id: trust an existing PMCID, else look it up by DOI."""
        pmcid = (getattr(study, "pmcid", None) or "").strip()
        if pmcid:
            if self._exists(f"/papers/{pmcid}"):
                return pmcid
        doi = (getattr(study, "doi", None) or "").strip()
        if doi:
            rc, out, _ = self._cli(["lookup", "doi", doi], binary=False)
            if rc == 0 and out:
                pid = _first_pmcid(out)
                if pid and self._exists(f"/papers/{pid}"):
                    return pid
        return None

    def _exists(self, vpath: str) -> bool:
        rc, out, _ = self._cli(["ls", vpath], binary=False)
        return rc == 0 and bool(out) and "ERR:" not in out and "not found" not in out.lower()

    # -- figures (real image bytes) ----------------------------------------------
    def _figures(self, study, paper_id, base, dest_dir: Path) -> list[ResearchAsset]:
        rc, out, _ = self._cli(["ls", f"{base}/figures/"], binary=False)
        if rc != 0 or not out:
            return []
        names = _dedupe_figures(_parse_ls(out))[: self.max_figures]
        assets: list[ResearchAsset] = []
        for name in names:
            vpath = f"{base}/figures/{name}"
            local = dest_dir / name
            if not (local.exists() and local.stat().st_size > 0):
                rc2, data, _ = self._cli(["cat", vpath], binary=True)
                if rc2 != 0 or not data or not _is_image(data):
                    continue
                local.parent.mkdir(parents=True, exist_ok=True)
                local.write_bytes(data)
            assets.append(self._asset(
                study, paper_id, "figure", name, url=f"paperclip://{vpath}",
                local_path=local, file_type=_ext(name) or "image",
                detail=f"paperclip figure {vpath}"))
        return assets

    # -- supplements (enumerable, but bytes gated -> pointers) --------------------
    def _supplements(self, study, paper_id, base) -> list[ResearchAsset]:
        rc, out, _ = self._cli(["ls", f"{base}/supplements/"], binary=False)
        if rc != 0 or not out:
            return []
        assets: list[ResearchAsset] = []
        for name in _parse_ls(out):
            atype = _SUPP_TYPE.get(_ext(name) or "", "supplement")
            vpath = f"{base}/supplements/{name}"
            a = self._asset(
                study, paper_id, atype, name, url=f"paperclip://{vpath}",
                local_path=None, file_type=_ext(name),
                detail=f"paperclip supplement listing {vpath}")
            # The bytes are in the corpus but gated behind paperclip's GCS download in this build.
            a.access_status = "requires_free_account"
            a.failure_reason = "paperclip binary supplement download not available (GCS-gated)"
            assets.append(a)
        return assets

    # -- full text (optional) -----------------------------------------------------
    def _fulltext(self, study, paper_id, base, dest_dir: Path) -> list[ResearchAsset]:
        rc, data, _ = self._cli(["cat", f"{base}/content.lines"], binary=True)
        if rc != 0 or not data:
            return []
        local = dest_dir / "content.lines.txt"
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(data)
        return [self._asset(study, paper_id, "article", "full text (paperclip)",
                            url=f"paperclip://{base}/content.lines", local_path=local,
                            file_type="txt", detail="paperclip content.lines")]

    # -- helpers ------------------------------------------------------------------
    def _asset(self, study, paper_id, atype, label, *, url, local_path: Optional[Path],
               file_type, detail) -> ResearchAsset:
        validated = local_path is not None
        checksum = sha256_file(local_path) if validated else None
        size = local_path.stat().st_size if validated else None
        # ``label`` is a filename here (e.g. "NIHMS…-Data_File_S1.xlsx"); keep it verbatim. Do NOT
        # run it through normalize_label (that is for human labels like "Table S1" and would mangle
        # a filename). normalized_label is best-effort, only kept when it yields something sensible.
        norm = normalize_label(_label_hint(label))
        return ResearchAsset(
            asset_id=asset_id_for(study.study_id, atype, url),
            parent_article_id=study.study_id,
            label=label, asset_type=atype, url=url,
            source="paperclip", file_type=file_type,
            access_status="open" if validated else "unknown",
            checksum=checksum, size_bytes=size,
            local_path=str(local_path) if local_path else None,
            validated=True if validated else None, confidence=0.85,
            normalized_label=norm, normalized_filename=normalize_filename(label),
            evidence=[AssetEvidence(source="paperclip", detail=detail, locator=f"paperclip:{paper_id}",
                                    url=url, confidence=0.85)],
        )

    def _cli(self, args: list, *, binary: bool) -> tuple:
        try:
            return self._run([self.binary, *args], binary)
        except Exception as exc:  # noqa: BLE001
            self._log("paperclip_cli_error", args=str(args), error=str(exc))
            return 127, (b"" if binary else ""), str(exc)

    def _subprocess_runner(self, argv: list, binary: bool) -> tuple:
        proc = subprocess.run(argv, capture_output=True, timeout=self.timeout)  # noqa: S603
        out = proc.stdout if binary else proc.stdout.decode("utf-8", "replace")
        return proc.returncode, out, proc.stderr.decode("utf-8", "replace")

    def _log(self, event, **kw) -> None:
        if self.log is not None:
            try:
                self.log.log(event=event, **kw)
            except Exception:  # noqa: BLE001
                pass


# -- module-level parsing helpers (pure, easily tested) ------------------------------
def _parse_ls(text: str) -> list[str]:
    """Extract filenames from a paperclip ``ls`` body (whitespace-separated, skip notes/errors)."""
    names: list[str] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith(("(", "💡", "ERR", "Try:", "[")):
            continue
        for tok in s.split():
            if "." in tok and "/" not in tok and not tok.startswith("("):
                names.append(tok)
    # preserve order, drop dups
    seen: set[str] = set()
    return [n for n in names if not (n in seen or seen.add(n))]


def _dedupe_figures(names: list[str]) -> list[str]:
    """Paperclip lists each figure as both .gif and .jpg; keep one per stem, preferring raster jpg/png."""
    pref = {"jpg": 3, "jpeg": 3, "png": 2, "tiff": 1, "gif": 0}
    best: dict[str, str] = {}
    for n in names:
        stem = n.rsplit(".", 1)[0]
        if stem not in best or pref.get(_ext(n) or "", -1) > pref.get(_ext(best[stem]) or "", -1):
            best[stem] = n
    # keep first-seen stem order
    out, seen = [], set()
    for n in names:
        stem = n.rsplit(".", 1)[0]
        if stem not in seen:
            seen.add(stem)
            out.append(best[stem])
    return out


def _ext(name: str) -> Optional[str]:
    return name.rsplit(".", 1)[1].lower() if "." in name else None


def _label_hint(name: str) -> str:
    """Derive a human label hint from a supplement filename for normalized_label matching.

    "NIHMS1869253-supplement-Data_File_S1.xlsx" -> "Data File S1". Best-effort; normalize_label
    decides whether it maps to a canonical supplement label.
    """
    import re
    stem = name.rsplit(".", 1)[0]
    stem = re.sub(r"^NIHMS\d+[-_]?", "", stem, flags=re.I)
    stem = re.sub(r"^supplement[-_]?", "", stem, flags=re.I)
    return stem.replace("_", " ").replace("-", " ").strip()


def _is_image(data: bytes) -> bool:
    return sniff_magic(data[:64]) in _IMAGE_MAGIC or data[:3] == b"\xff\xd8\xff" or data[:8] == b"\x89PNG\r\n\x1a\n"


def _first_pmcid(text: str) -> Optional[str]:
    import re
    m = re.search(r"\bPMC\d{4,}\b", text)
    return m.group(0) if m else None
