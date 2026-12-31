"""Step 8: PDF -> structured text via Docling.

Docling is an optional, heavy dependency (it pulls in ML runtimes), so it is imported lazily.
When it is not installed, conversion is recorded with status ``skipped`` and an explicit reason
rather than failing the run. Every conversion records the Docling version and a timestamp.
"""

from __future__ import annotations

import importlib
import importlib.metadata as importlib_metadata
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .config import Config
from .logging_utils import JsonlLogger
from .models import FetchedFile, StructuredTextArtifact


def _docling_version() -> Optional[str]:
    try:
        return importlib_metadata.version("docling")
    except importlib_metadata.PackageNotFoundError:
        return None


class DoclingConverter:
    """Thin wrapper around ``docling.document_converter.DocumentConverter``."""

    def __init__(self, cfg: Optional[Config] = None, log: Optional[JsonlLogger] = None) -> None:
        self.cfg = cfg
        self.log = log
        self._converter: Any = None  # lazily constructed DocumentConverter

    @property
    def available(self) -> bool:
        return importlib.util.find_spec("docling") is not None

    def ensure_available(self, auto_install: bool = True) -> bool:
        """Ensure Docling is importable, pip-installing it into the current env if missing.

        Per the project's preference, the agent installs Docling on demand when it runs. This
        is opt-out: pass ``auto_install=False`` or set ``RETRIEVAL_AGENT_AUTO_INSTALL_DOCLING=0``.

        The install is driven by ``extraction.yaml -> pdf.docling_install`` (``only_binary`` +
        version ``specs``), which by default forces wheels and pins numpy/scipy to glibc-2.17
        compatible versions so it works on CentOS 7 hosts like Sherlock. Heavy ML wheels are
        large — point ``PIP_CACHE_DIR``/``HF_HOME`` at ``$SCRATCH`` and run inside a Slurm job.
        """
        if self.available:
            return True
        env_optout = os.environ.get("RETRIEVAL_AGENT_AUTO_INSTALL_DOCLING", "1") == "0"
        if not auto_install or env_optout:
            return False
        install_cfg = (self.cfg.extraction.get("pdf", {}) if self.cfg else {}).get(
            "docling_install", {}
        )
        specs = install_cfg.get("specs") or ["numpy<2", "scipy<1.14", "docling>=2.0,<3"]
        only_binary = install_cfg.get("only_binary", True)
        cmd = [sys.executable, "-m", "pip", "install", "--quiet"]
        if only_binary:
            cmd.append("--only-binary=:all:")
        cmd.extend(specs)
        self._emit("docling_install_start", specs=specs, only_binary=only_binary, python=sys.executable)
        try:
            subprocess.run(cmd, check=True)
        except (subprocess.CalledProcessError, OSError) as exc:
            self._emit("docling_install_failed", error=str(exc))
            return False
        importlib.invalidate_caches()
        ok = self.available
        self._emit("docling_install_done", available=ok, version=_docling_version())
        return ok

    def _docling_opts(self) -> dict[str, Any]:
        return (self.cfg.extraction.get("pdf", {}) if self.cfg else {}).get("docling", {})

    def _get_converter(self) -> Any:
        """Build a DocumentConverter with image generation + table structure enabled."""
        if self._converter is not None:
            return self._converter
        opts = self._docling_opts()
        try:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            from docling.document_converter import DocumentConverter, PdfFormatOption

            pipeline = PdfPipelineOptions()
            pipeline.do_ocr = bool(opts.get("do_ocr", False))
            pipeline.do_table_structure = bool(opts.get("do_table_structure", True))
            pipeline.images_scale = float(opts.get("images_scale", 2.0))
            pipeline.generate_picture_images = bool(opts.get("generate_picture_images", True))
            pipeline.generate_page_images = bool(opts.get("generate_page_images", True))
            self._converter = DocumentConverter(
                format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline)}
            )
        except Exception as exc:  # noqa: BLE001 - fall back to defaults if the API differs
            self._emit("docling_pipeline_fallback", error=str(exc))
            module = importlib.import_module("docling.document_converter")
            self._converter = module.DocumentConverter()
        return self._converter

    def convert(
        self, pdf_path: str | Path, md_out: str | Path, json_out: str | Path,
        *, artifact_id: str = "", file_id: Optional[str] = None,
    ) -> StructuredTextArtifact:
        pdf_path = Path(pdf_path)
        md_out = Path(md_out)
        json_out = Path(json_out)
        version = _docling_version()

        if not self.available:
            self._emit("docling_skipped", artifact_id=artifact_id, reason="docling_not_installed")
            return StructuredTextArtifact(
                artifact_id=artifact_id, file_id=file_id, status="skipped",
                docling_version=version, failure_reason="docling_not_installed",
            )

        assets_dir = md_out.parent / f"{artifact_id or md_out.stem}_assets"
        try:
            from docling_core.types.doc import ImageRefMode

            converter = self._get_converter()
            result = converter.convert(str(pdf_path))
            doc = result.document
            md_out.parent.mkdir(parents=True, exist_ok=True)
            assets_dir.mkdir(parents=True, exist_ok=True)

            # Markdown with referenced (on-disk) images; JSON with image placeholders to stay small.
            try:
                doc.save_as_markdown(md_out, image_mode=ImageRefMode.REFERENCED, artifacts_dir=assets_dir)
                markdown = md_out.read_text(encoding="utf-8")
            except Exception as exc:  # noqa: BLE001 - fall back to plain markdown
                self._emit("docling_md_fallback", artifact_id=artifact_id, error=str(exc))
                markdown = doc.export_to_markdown()
                md_out.write_text(markdown, encoding="utf-8")
            try:
                doc.save_as_json(json_out, image_mode=ImageRefMode.PLACEHOLDER)
            except Exception:  # noqa: BLE001
                json_out.write_text(doc.model_dump_json(indent=2), encoding="utf-8")

            image_assets = self._collect_images(assets_dir)
            table_assets = self._export_tables(doc, assets_dir) if self._docling_opts().get(
                "export_tables", True) else []
            n_captions = _count_captions(markdown)
        except Exception as exc:  # noqa: BLE001 - one bad PDF must not abort the run
            self._emit("docling_failed", artifact_id=artifact_id, error=str(exc))
            return StructuredTextArtifact(
                artifact_id=artifact_id, file_id=file_id, status="failed",
                docling_version=version, failure_reason=str(exc),
            )

        self._emit("docling_converted", artifact_id=artifact_id, version=version,
                   n_chars=len(markdown), n_images=len(image_assets),
                   n_tables=len(table_assets), n_captions=n_captions)
        return StructuredTextArtifact(
            artifact_id=artifact_id, file_id=file_id, status="converted",
            markdown_path=str(md_out), docling_json_path=str(json_out), assets_dir=str(assets_dir),
            image_assets=image_assets, table_assets=table_assets,
            docling_version=version, converted_at=datetime.now(timezone.utc),
            n_chars=len(markdown), n_captions=n_captions,
        )

    def _collect_images(self, assets_dir: Path) -> list[dict[str, Any]]:
        from .checksums import sha256_file

        out: list[dict[str, Any]] = []
        if not assets_dir.exists():
            return out
        for p in sorted(assets_dir.rglob("*")):
            if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff") and p.is_file():
                out.append({"filename": p.name, "path": str(p), "bytes": p.stat().st_size,
                            "sha256": sha256_file(p)})
        return out

    def _export_tables(self, doc: Any, assets_dir: Path) -> list[dict[str, Any]]:
        from .checksums import sha256_file

        min_cols = int(self._docling_opts().get("table_min_cols", 2))
        tables_dir = assets_dir / "tables"
        out: list[dict[str, Any]] = []
        tables = getattr(doc, "tables", None) or []
        if not tables:
            return out
        tables_dir.mkdir(parents=True, exist_ok=True)
        for i, table in enumerate(tables, start=1):
            try:
                df = table.export_to_dataframe()
            except Exception:  # noqa: BLE001
                df = None
            # Filter out single-column "tables" (usually mis-detected reference lists / text).
            if df is not None and getattr(df, "shape", (0, 0))[1] < min_cols:
                self._emit("table_skipped", index=i, cols=int(df.shape[1]), reason="too_few_columns")
                continue
            written: list[tuple[Path, str]] = []
            if df is not None:
                try:
                    path = tables_dir / f"table_{i}.csv"
                    path.write_text(df.to_csv(index=False), encoding="utf-8")
                    written.append((path, "csv"))
                except Exception:  # noqa: BLE001
                    pass
            try:
                html = _table_html(table, doc)
                if html:
                    path = tables_dir / f"table_{i}.html"
                    path.write_text(html, encoding="utf-8")
                    written.append((path, "html"))
            except Exception:  # noqa: BLE001
                pass
            for path, fmt in written:
                out.append({"filename": path.name, "path": str(path), "format": fmt,
                            "bytes": path.stat().st_size, "sha256": sha256_file(path)})
        return out

    def _emit(self, event: str, **fields: Any) -> None:
        if self.log is not None:
            self.log.log(event=event, **fields)


def _table_html(table: Any, doc: Any) -> Optional[str]:
    try:
        return table.export_to_html(doc=doc)
    except TypeError:
        return table.export_to_html()


_CAPTION_RE = re.compile(r"^\s*(Figure|Fig\.?|Table)\s+S?\d+", re.IGNORECASE | re.MULTILINE)


def _count_captions(markdown: str) -> int:
    return len(_CAPTION_RE.findall(markdown or ""))
