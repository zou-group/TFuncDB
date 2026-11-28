"""Archive unpacking (zip + tar) using the standard library.

Bounded by member count and total uncompressed size, and hardened against path traversal
("zip slip"): members that would escape the destination directory are skipped.
"""

from __future__ import annotations

import tarfile
import zipfile
from pathlib import Path


def is_archive(path: str | Path) -> bool:
    p = Path(path)
    return zipfile.is_zipfile(p) or tarfile.is_tarfile(p)


def _safe_join(dest: Path, member_name: str) -> Path | None:
    target = (dest / member_name).resolve()
    if dest.resolve() not in target.parents and target != dest.resolve():
        return None
    return target


def unpack(path: str | Path, dest: str | Path, *, max_members: int = 500,
           max_bytes: int = 2 * 1024 * 1024 * 1024) -> list[Path]:
    """Extract ``path`` into ``dest``. Returns the list of extracted file paths."""
    src = Path(path)
    dest_dir = Path(dest)
    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []

    if zipfile.is_zipfile(src):
        with zipfile.ZipFile(src) as zf:
            total = 0
            for info in zf.infolist()[:max_members]:
                if info.is_dir():
                    continue
                total += info.file_size
                if total > max_bytes:
                    break
                out = _safe_join(dest_dir, info.filename)
                if out is None:
                    continue
                out.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as srcf, out.open("wb") as dstf:
                    dstf.write(srcf.read())
                extracted.append(out)
    elif tarfile.is_tarfile(src):
        with tarfile.open(src) as tf:
            total = 0
            for member in tf.getmembers()[:max_members]:
                if not member.isfile():
                    continue
                total += member.size
                if total > max_bytes:
                    break
                out = _safe_join(dest_dir, member.name)
                if out is None:
                    continue
                out.parent.mkdir(parents=True, exist_ok=True)
                extracted_file = tf.extractfile(member)
                if extracted_file is None:
                    continue
                with extracted_file as srcf, out.open("wb") as dstf:
                    dstf.write(srcf.read())
                extracted.append(out)
    return extracted
