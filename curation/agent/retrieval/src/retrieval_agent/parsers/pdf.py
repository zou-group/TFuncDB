"""PDF detection helpers (no third-party dependency).

Docling does the heavy conversion; this module only sniffs whether a file is a PDF so the
pipeline can route it correctly even when the MIME type or extension is missing/misleading.
"""

from __future__ import annotations

from pathlib import Path


def is_pdf(path: str | Path, mime: str | None = None) -> bool:
    if mime and "pdf" in mime.lower():
        return True
    p = Path(path)
    if p.suffix.lower() == ".pdf":
        return True
    try:
        with p.open("rb") as fh:
            return fh.read(5) == b"%PDF-"
    except OSError:
        return False
