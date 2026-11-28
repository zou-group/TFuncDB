"""Common source-adapter interface and shared HTTP/rate-limit/retry machinery."""

from __future__ import annotations

import abc
import hashlib
import time
from typing import Any, Optional

import requests

from ..cache import Cache
from ..config import Config
from ..logging_utils import JsonlLogger
from ..models import NormalizedRecord, Query, RawRecord


class Source(abc.ABC):
    """Base class for all source adapters.

    Subclasses implement :meth:`build_query_string`, :meth:`search`, and :meth:`normalize`.
    Shared concerns — rate limiting, retries, caching, and search logging — live here.
    """

    def __init__(self, name: str, cfg: Config, cache: Cache, search_log: JsonlLogger) -> None:
        self.name = name
        self.cfg = cfg
        self.cache = cache
        self.search_log = search_log
        self.source_cfg = cfg.source_config(name)
        self.defaults = cfg.source_defaults()
        self._last_request_ts = 0.0
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": "discovery-agent/0.1 (research use)"})

    # -- config helpers ------------------------------------------------------------
    def _opt(self, key: str, default: Any = None) -> Any:
        return self.source_cfg.get(key, self.defaults.get(key, default))

    @property
    def status(self) -> str:
        return self.source_cfg.get("status", "implemented")

    # -- rate limiting & HTTP ------------------------------------------------------
    def _throttle(self) -> None:
        min_interval = float(self.source_cfg.get("min_interval_seconds", 0.0))
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < min_interval:
            time.sleep(min_interval - elapsed)
        self._last_request_ts = time.monotonic()

    def _request(self, method: str, url: str, **kwargs: Any) -> requests.Response:
        """HTTP request with throttling and exponential-backoff retry on transient errors."""
        timeout = self._opt("timeout_seconds", 30)
        max_retries = int(self._opt("max_retries", 4))
        backoff = float(self._opt("backoff_base_seconds", 1.0))
        max_backoff = float(self._opt("max_backoff_seconds", 30.0))
        last_exc: Optional[Exception] = None
        for attempt in range(max_retries + 1):
            self._throttle()
            retry_after: Optional[float] = None
            try:
                resp = self._session.request(method, url, timeout=timeout, **kwargs)
            except requests.RequestException as exc:
                last_exc = exc
            else:
                if resp.status_code < 400:
                    return resp
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                    last_exc = requests.HTTPError(f"{resp.status_code} from {url}")
                    # Honor a server-provided Retry-After (seconds) on 429/503.
                    ra = resp.headers.get("Retry-After")
                    if ra:
                        try:
                            retry_after = float(ra)
                        except ValueError:
                            retry_after = None
                else:
                    resp.raise_for_status()
                    return resp
            sleep_for = retry_after if retry_after is not None else min(backoff * (2 ** attempt), max_backoff)
            self.search_log.log(
                event="retry", source=self.name, url=url, attempt=attempt + 1, sleep=sleep_for
            )
            time.sleep(sleep_for)
        assert last_exc is not None
        raise last_exc

    def _cached_json(self, namespace: str, key: str, fetch) -> tuple[Any, bool]:
        """Return ``(value, cache_hit)``; ``fetch`` is a zero-arg callable used on a miss."""
        cached = self.cache.get(namespace, key)
        if cached is not None:
            return cached, True
        value = fetch()
        self.cache.set(namespace, key, value)
        return value, False

    # -- title search --------------------------------------------------------------
    def search_by_title(self, title: str, max_records: int = 10) -> list[RawRecord]:
        """Look up records by an exact paper title.

        Builds a title-mode :class:`Query` and reuses the adapter's normal
        :meth:`search` path, so caching, logging, and normalization all apply. Adapters
        translate a title-mode query into their title-field syntax in
        :meth:`build_query_string`.
        """
        title = (title or "").strip()
        if not title:
            return []
        digest = hashlib.sha1(title.lower().encode("utf-8")).hexdigest()[:10]
        query = Query(
            query_id=f"title:{digest}",
            family="title_search",
            clauses=[[title]],
            search_type="title",
        )
        return self.search(query, max_records=max_records)

    # -- abstract interface --------------------------------------------------------
    @abc.abstractmethod
    def build_query_string(self, query: Query) -> str:
        """Translate a conceptual :class:`Query` into this source's query syntax."""

    @abc.abstractmethod
    def search(self, query: Query, max_records: int) -> list[RawRecord]:
        """Execute a search and return raw records (handling pagination + caching)."""

    @abc.abstractmethod
    def normalize(self, raw: RawRecord) -> NormalizedRecord:
        """Convert one raw record into a :class:`NormalizedRecord`."""
