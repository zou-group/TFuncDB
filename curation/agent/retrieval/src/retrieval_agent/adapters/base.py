"""Shared HTTP client and the common adapter interface.

``HttpClient`` centralizes throttling, retry, caching, and streaming downloads so resolution,
the fetcher, and every adapter share one well-behaved network layer. ``Adapter`` is the clean
boundary each source implements: ``applies(study)`` + ``enumerate(study)``.
"""

from __future__ import annotations

import abc
import os
import time
from pathlib import Path
from typing import Any, Callable, Optional

import requests

from ..cache import Cache
from ..checksums import sha256_file
from ..config import Config
from ..logging_utils import JsonlLogger
from ..models import ArtifactRecord, CanonicalStudyRecord

# Transient HTTP statuses worth retrying.
_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})


class HttpClient:
    """Throttled, retrying, cache-aware HTTP client.

    JSON/text GETs are cached by a stable key (deterministic resolution + metadata). Binary
    downloads stream to disk and are never cached in the JSON store.
    """

    def __init__(self, cfg: Config, cache: Cache, log: JsonlLogger) -> None:
        self.cfg = cfg
        self.cache = cache
        self.log = log
        self.defaults = cfg.defaults()
        self._last_request_ts = 0.0
        self._session = requests.Session()
        # An honest User-Agent that names this tool, with the operator's contact address when
        # RETRIEVAL_AGENT_EMAIL is set (API etiquette for NCBI/EBI/Crossref). A server that
        # refuses automated clients is recorded as a gap; the client does not pose as a browser.
        ua = self.defaults.get("user_agent", "retrieval-agent/0.1")
        contact = os.environ.get("RETRIEVAL_AGENT_EMAIL", "").strip()
        if contact:
            ua = f"{ua} (mailto:{contact})"
        self._session.headers.update({
            "User-Agent": ua,
            "Accept": "*/*",
            "Accept-Language": "en-US,en;q=0.9",
        })

    # -- helpers -------------------------------------------------------------------
    def _opt(self, key: str, default: Any = None) -> Any:
        return self.defaults.get(key, default)

    def _throttle(self) -> None:
        min_interval = float(self.defaults.get("min_interval_seconds", 0.0))
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < min_interval:
            time.sleep(min_interval - elapsed)
        self._last_request_ts = time.monotonic()

    def request(self, method: str, url: str, *, stream: bool = False, **kwargs: Any) -> requests.Response:
        """HTTP request with throttling and exponential-backoff retry on transient errors."""
        timeout = self._opt("timeout_seconds", 60)
        max_retries = int(self._opt("max_retries", 4))
        backoff = float(self._opt("backoff_base_seconds", 1.0))
        last_exc: Optional[Exception] = None
        for attempt in range(max_retries + 1):
            self._throttle()
            try:
                resp = self._session.request(method, url, timeout=timeout, stream=stream, **kwargs)
            except requests.RequestException as exc:
                last_exc = exc
            else:
                if resp.status_code < 400:
                    return resp
                if resp.status_code in _RETRY_STATUSES and attempt < max_retries:
                    last_exc = requests.HTTPError(f"{resp.status_code} from {url}")
                else:
                    return resp  # 4xx (other than 429): surface to caller, don't raise.
            sleep_for = backoff * (2 ** attempt)
            self.log.log(event="http_retry", url=url, attempt=attempt + 1, sleep=sleep_for)
            time.sleep(sleep_for)
        assert last_exc is not None
        raise last_exc

    def get_json(
        self, url: str, *, params: Optional[dict] = None, namespace: str = "http", use_cache: bool = True
    ) -> tuple[Optional[Any], bool]:
        """GET and parse JSON. Returns ``(data_or_None, cache_hit)``."""
        return self._cached(namespace, ("json", url, params), use_cache, lambda r: _safe_json(r), url, params)

    def get_text(
        self, url: str, *, params: Optional[dict] = None, namespace: str = "http", use_cache: bool = True
    ) -> tuple[Optional[str], bool]:
        """GET and return text. Returns ``(text_or_None, cache_hit)``."""
        return self._cached(namespace, ("text", url, params), use_cache, lambda r: r.text, url, params)

    def _cached(
        self,
        namespace: str,
        key_parts: tuple,
        use_cache: bool,
        extract: Callable[[requests.Response], Any],
        url: str,
        params: Optional[dict],
    ) -> tuple[Optional[Any], bool]:
        key = Cache.make_key(*key_parts)
        if use_cache:
            cached = self.cache.get(namespace, key)
            if cached is not None:
                return cached.get("value"), True
        try:
            resp = self.request("GET", url, params=params)
        except requests.RequestException as exc:
            self.log.log(event="http_error", url=url, error=str(exc))
            return None, False
        if resp.status_code >= 400:
            self.log.log(event="http_status", url=url, status=resp.status_code)
            return None, False
        value = extract(resp)
        if use_cache and value is not None:
            self.cache.set(namespace, key, {"value": value, "url": resp.url})
        return value, False

    def head(self, url: str) -> dict[str, Any]:
        """Probe a URL without downloading the body. Returns status + content metadata.

        Falls back to a ranged GET when a server rejects HEAD (some CDNs return 405/501).
        """
        out: dict[str, Any] = {"status": None, "content_length": None, "content_type": None,
                               "resolved_url": None}
        try:
            resp = self.request("HEAD", url)
            if resp.status_code in (405, 501):
                resp = self.request("GET", url, stream=True, headers={"Range": "bytes=0-0"})
                resp.close()
        except requests.RequestException as exc:
            out["error"] = str(exc)
            return out
        out["status"] = resp.status_code
        out["resolved_url"] = resp.url
        cl = resp.headers.get("Content-Length")
        out["content_length"] = int(cl) if cl and cl.isdigit() else None
        out["content_type"] = (resp.headers.get("Content-Type", "").split(";")[0].strip() or None)
        return out

    def download(self, url: str, dest: Path, headers: Optional[dict] = None) -> dict[str, Any]:
        """Stream ``url`` to ``dest``. Returns a fetch-result dict (never raises on HTTP).

        ``headers`` adds request headers for this call only (e.g. an Accept header).
        """
        max_bytes = int(self._opt("max_download_bytes", 500 * 1024 * 1024))
        result: dict[str, Any] = {
            "requested_url": url,
            "resolved_url": None,
            "http_status": None,
            "mime_type": None,
            "file_size": None,
            "local_path": None,
            "sha256": None,
            "ok": False,
            "failure_reason": None,
        }
        # FTP (e.g. NCBI PMC OA packages) — `requests` has no FTP adapter, so stream via urllib.
        if url.lower().startswith("ftp://"):
            return self._download_ftp(url, dest, result, max_bytes)
        try:
            resp = self.request("GET", url, stream=True, headers=headers or None)
        except requests.RequestException as exc:
            result["failure_reason"] = f"request_error: {exc}"
            return result
        result["http_status"] = resp.status_code
        result["resolved_url"] = resp.url
        result["mime_type"] = resp.headers.get("Content-Type", "").split(";")[0].strip() or None
        if resp.status_code >= 400:
            result["failure_reason"] = f"http_{resp.status_code}"
            resp.close()
            return result
        dest.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        try:
            with dest.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=1 << 16):
                    if not chunk:
                        continue
                    written += len(chunk)
                    if written > max_bytes:
                        result["failure_reason"] = f"exceeded_max_download_bytes ({max_bytes})"
                        fh.close()
                        dest.unlink(missing_ok=True)
                        return result
                    fh.write(chunk)
        except OSError as exc:
            result["failure_reason"] = f"write_error: {exc}"
            return result
        finally:
            resp.close()
        result["file_size"] = written
        result["local_path"] = str(dest)
        result["sha256"] = sha256_file(dest)
        result["ok"] = True
        return result

    def _download_ftp(self, url: str, dest: Path, result: dict, max_bytes: int) -> dict[str, Any]:
        """Stream an ``ftp://`` URL via urllib. Degrades cleanly where FTP egress is blocked."""
        import socket
        import urllib.error
        import urllib.request

        result["resolved_url"] = url
        timeout = float(self._opt("ftp_timeout_seconds", self._opt("timeout_seconds", 60)))
        dest.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp, dest.open("wb") as fh:
                while True:
                    chunk = resp.read(1 << 16)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > max_bytes:
                        result["failure_reason"] = f"exceeded_max_download_bytes ({max_bytes})"
                        dest.unlink(missing_ok=True)
                        return result
                    fh.write(chunk)
        except (urllib.error.URLError, socket.timeout, OSError, EOFError) as exc:
            # Common on clusters where outbound FTP is firewalled — record, don't crash.
            result["failure_reason"] = f"ftp_error: {exc}"
            dest.unlink(missing_ok=True)
            self.log.log(event="ftp_download_failed", url=url, error=str(exc))
            return result
        result["http_status"] = 200
        result["file_size"] = written
        result["local_path"] = str(dest)
        result["sha256"] = sha256_file(dest)
        result["ok"] = True
        return result


def _safe_json(resp: requests.Response) -> Optional[Any]:
    try:
        return resp.json()
    except ValueError:
        return None


class Adapter(abc.ABC):
    """Base class for retrieval source adapters.

    Adapters enumerate the artifacts directly or accession-linked to a *known* study. They must
    not perform broad keyword discovery. Each adapter is constructed from its config and the
    shared HTTP client.
    """

    def __init__(self, name: str, cfg: Config, http: HttpClient, log: JsonlLogger) -> None:
        self.name = name
        self.cfg = cfg
        self.http = http
        self.log = log
        self.source_cfg = cfg.source_config(name)

    @property
    def status(self) -> str:
        return self.source_cfg.get("status", "implemented")

    @abc.abstractmethod
    def applies(self, study: CanonicalStudyRecord) -> bool:
        """Whether this adapter has anything to enumerate for ``study``."""

    @abc.abstractmethod
    def enumerate(self, study: CanonicalStudyRecord) -> list[ArtifactRecord]:
        """Enumerate this source's artifacts for ``study`` (no broad search)."""
