"""Minimal XLSX inspection via the standard library.

An ``.xlsx`` file is a zip of XML parts; we can detect it and list its sheet names without any
third-party dependency. Used only to enrich file-normalization metadata.
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

_SHEET_RE = re.compile(r'<sheet[^>]*\bname="([^"]+)"', re.IGNORECASE)


def is_xlsx(path: str | Path) -> bool:
    p = Path(path)
    if not zipfile.is_zipfile(p):
        return False
    try:
        with zipfile.ZipFile(p) as zf:
            names = set(zf.namelist())
        return "xl/workbook.xml" in names
    except (zipfile.BadZipFile, OSError):
        return False


def sheet_names(path: str | Path) -> list[str]:
    try:
        with zipfile.ZipFile(Path(path)) as zf:
            xml = zf.read("xl/workbook.xml").decode("utf-8", errors="replace")
    except (KeyError, zipfile.BadZipFile, OSError):
        return []
    return _SHEET_RE.findall(xml)
