"""Steps 5-7 (download side): fetch accessible artifacts and fingerprint the bytes.

Only file-like artifacts whose licensing assessment does not forbid download are fetched. Every
attempt yields a :class:`FetchedFile` (including ``restricted``/``failed``/``skipped`` ones) so
nothing is silently dropped. Fetched bytes are the source-of-truth local artifact; their
``file_id`` and SHA256 are derived from the content.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from .checksums import file_id_for, sha256_file
from .file_normalization import annotate, filename_from_url
from .logging_utils import JsonlLogger
from .models import ArtifactRecord, FetchedFile
from .adapters.base import HttpClient


class Fetcher:
    def __init__(self, http: HttpClient, log: JsonlLogger, raw_root: Path) -> None:
        self.http = http
        self.log = log
        self.raw_root = Path(raw_root)

    def fetch(self, artifact: ArtifactRecord, study_id: str) -> Optional[FetchedFile]:
        """Fetch one artifact. Returns ``None`` for non-file artifacts (pages/pointers)."""
        if not artifact.fetchable:
            return None

        if not artifact.url:
            return FetchedFile(
                artifact_id=artifact.artifact_id, fetch_status="skipped",
                failure_reason="no_url",
            )

        if artifact.license.download_allowed is False:
            self.log.log(event="fetch_restricted", artifact_id=artifact.artifact_id,
                         url=artifact.url, access=artifact.license.access_status)
            return FetchedFile(
                artifact_id=artifact.artifact_id, fetch_status="restricted",
                requested_url=artifact.url,
                failure_reason=f"download not allowed (access={artifact.license.access_status})",
            )

        dest = self._dest_path(study_id, artifact)

        # Idempotency: if we already have this file on disk, reuse it instead of re-downloading
        # (re-runs of large studies should not re-pull hundreds of MB).
        if dest.exists() and dest.stat().st_size > 0:
            sha = sha256_file(dest)
            fetched = FetchedFile(
                artifact_id=artifact.artifact_id, file_id=file_id_for(sha), fetch_status="fetched",
                requested_url=artifact.url, resolved_url=artifact.url,
                file_size=dest.stat().st_size, local_path=str(dest), sha256=sha,
            )
            annotate(fetched, source_url=artifact.url)
            self.log.log(event="fetch_reused", artifact_id=artifact.artifact_id,
                         file_id=fetched.file_id, bytes=fetched.file_size, local_path=str(dest))
            return fetched

        result = self.http.download(artifact.url, dest)
        if not result["ok"]:
            self.log.log(event="fetch_failed", artifact_id=artifact.artifact_id,
                         url=artifact.url, status=result.get("http_status"),
                         reason=result.get("failure_reason"))
            return FetchedFile(
                artifact_id=artifact.artifact_id, fetch_status="failed",
                requested_url=artifact.url, resolved_url=result.get("resolved_url"),
                http_status=result.get("http_status"), mime_type=result.get("mime_type"),
                failure_reason=result.get("failure_reason"),
            )

        sha = result["sha256"]
        fetched = FetchedFile(
            artifact_id=artifact.artifact_id, file_id=file_id_for(sha), fetch_status="fetched",
            requested_url=artifact.url, resolved_url=result.get("resolved_url"),
            http_status=result.get("http_status"), mime_type=result.get("mime_type"),
            file_size=result.get("file_size"), local_path=result.get("local_path"), sha256=sha,
        )
        annotate(fetched, source_url=artifact.url)
        self.log.log(event="fetch_ok", artifact_id=artifact.artifact_id, file_id=fetched.file_id,
                     bytes=fetched.file_size, sha256=sha, type=fetched.inferred_type)
        return fetched

    def _dest_path(self, study_id: str, artifact: ArtifactRecord) -> Path:
        name = filename_from_url(artifact.url, f"{artifact.artifact_id}.bin")
        return self.raw_root / study_id / f"{artifact.artifact_id}__{name}"
