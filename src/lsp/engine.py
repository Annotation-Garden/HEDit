"""HTTP client for the hed-lsp daemon (`POST /v1/suggest`).

The hed-lsp daemon serves the HED engine over HTTP, so HEDit no longer
has to build hed-lsp and hold a Node child per process. `HedEngineClient`
has the same `suggest()` signature and result types as `HedLspClient`,
so the workflow and validation agent accept either.

The daemon URL comes from `HED_LSP_URL` (default: the public instance at
https://hedtools.org/hed-lsp). On hedtools the containers reach the
daemon over the `hed-lsp` Docker network instead, which gives HEDit its
own client address for the daemon's rate limit.

When the daemon cannot be reached, `suggest()` returns a failure result
and callers skip suggestions, as they do without any client. The first
failure in a process is logged as a warning, later ones at debug. After a
transport error or timeout, calls are skipped for 60 s, and a malformed
`HED_LSP_URL` turns suggestions off instead of raising.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Any, Protocol

import httpx

from src.lsp.client import HedSuggestion, HedSuggestResult

logger = logging.getLogger(__name__)

DEFAULT_HED_LSP_URL = "https://hedtools.org/hed-lsp"
DEFAULT_TIMEOUT_SECONDS = 10.0
# Connecting gets a shorter budget than the whole call, so a daemon that is
# down (or a dropped route) costs seconds, not the full timeout.
DEFAULT_CONNECT_TIMEOUT_SECONDS = 2.0
# After a transport error or timeout, calls are skipped for this long, so a
# hung or unreachable daemon does not add its timeout to every request.
UNAVAILABLE_COOLDOWN_SECONDS = 60.0
# A 429 or 503 is retried once, and only when the daemon asks for a wait
# this short; a longer wait (a schema in backoff, an exhausted bucket) is
# not worth holding an annotation request for.
MAX_RETRY_AFTER_SECONDS = 5.0
# Batch limits of the daemon contract (MAX_QUERIES, MAX_SEMANTIC_QUERIES);
# larger batches are split so they are never refused as BATCH_TOO_LARGE.
MAX_QUERIES_PER_REQUEST = 50
MAX_SEMANTIC_QUERIES_PER_REQUEST = 20

_RETRYABLE_STATUSES = frozenset({429, 503})

# One warning per process when the daemon fails; later failures go to debug
# so an unreachable daemon does not flood the log with one line per request.
_failure_warned = False


class TagSuggester(Protocol):
    """What the workflow and validation agent need from a suggestion client."""

    async def suggest(self, *queries: str, use_semantic: bool | None = None) -> HedSuggestResult:
        """Return tag suggestions for each query."""

    async def shutdown(self) -> None:
        """Release the client's resources."""


def _log_failure(message: str) -> None:
    global _failure_warned
    if not _failure_warned:
        _failure_warned = True
        logger.warning(
            "%s; continuing without tag suggestions (later failures are logged at debug)",
            message,
        )
    else:
        logger.debug("%s", message)


def _parse_retry_after(value: str | None) -> float | None:
    """Return `Retry-After` in seconds, or None when absent or not a number.

    The daemon always sends whole seconds; an HTTP date is treated as
    unknown, which means no retry.
    """
    if value is None:
        return None
    try:
        seconds = float(value.strip())
    except ValueError:
        return None
    return seconds if seconds >= 0 else None


class HedEngineClient:
    """Tag suggestions from the hed-lsp daemon over HTTP."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        schema_version: str = "8.4.0",
        max_results: int = 10,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT_SECONDS,
        max_retry_after: float = MAX_RETRY_AFTER_SECONDS,
        cooldown: float = UNAVAILABLE_COOLDOWN_SECONDS,
    ) -> None:
        url = base_url or os.environ.get("HED_LSP_URL") or DEFAULT_HED_LSP_URL
        self._base_url = url.rstrip("/")
        self._schema_version = schema_version
        self._max_results = max_results
        self._timeout = httpx.Timeout(timeout, connect=connect_timeout)
        self._max_retry_after = max_retry_after
        self._cooldown = cooldown
        # Monotonic time before which calls are skipped after a transport error.
        self._unavailable_until = 0.0
        # A URL that cannot be used makes this client behave as no client:
        # every call returns a failure result, and suggest() never raises.
        self._config_error = _check_url(self._base_url)
        if self._config_error is not None:
            _log_failure(self._config_error)
        # The HTTP client is bound to the event loop it was created on; the
        # CLI may run commands on separate loops, so it is rebuilt per loop.
        self._http: httpx.AsyncClient | None = None
        self._http_loop: asyncio.AbstractEventLoop | None = None

    @property
    def base_url(self) -> str:
        """The daemon URL this client calls."""
        return self._base_url

    async def _client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        if self._http is None or self._http_loop is not loop or self._http.is_closed:
            if self._http is not None and self._http_loop is loop:
                await self._http.aclose()
            self._http = httpx.AsyncClient(
                base_url=self._base_url,
                timeout=self._timeout,
                headers={"Accept": "application/json"},
            )
            self._http_loop = loop
        return self._http

    async def _post_suggest(self, body: dict[str, Any]) -> httpx.Response:
        """POST one suggest request, retrying once on a short 429 or 503."""
        client = await self._client()
        response = await client.post("/v1/suggest", json=body)
        if response.status_code in _RETRYABLE_STATUSES:
            wait = _parse_retry_after(response.headers.get("Retry-After"))
            if wait is not None and wait <= self._max_retry_after:
                await asyncio.sleep(wait)
                response = await client.post("/v1/suggest", json=body)
        return response

    async def suggest(
        self,
        *queries: str,
        use_semantic: bool | None = None,
    ) -> HedSuggestResult:
        """Ask the daemon for tag suggestions and return all of them.

        Mirrors `HedLspClient.suggest`: `raw` maps each query to its tags
        in the daemon's order, and `suggestions` is the flat list of
        unique tags. A query the daemon rejects on its own item (blank,
        too long) is left out; the others still return.
        """
        if not queries:
            return HedSuggestResult(success=False, error="No queries provided")
        if self._config_error is not None:
            return HedSuggestResult(success=False, error=self._config_error)
        if time.monotonic() < self._unavailable_until:
            message = f"hed-lsp daemon at {self._base_url} skipped during cool-down"
            logger.debug("%s", message)
            return HedSuggestResult(success=False, error=message)

        chunk_size = MAX_SEMANTIC_QUERIES_PER_REQUEST if use_semantic else MAX_QUERIES_PER_REQUEST
        raw_clean: dict[str, list[str]] = {}
        suggestions: list[HedSuggestion] = []
        seen: set[str] = set()

        def failure(message: str) -> HedSuggestResult:
            # Keep what earlier chunks returned; the result is still a failure.
            _log_failure(message)
            return HedSuggestResult(
                success=False, suggestions=suggestions, error=message, raw=raw_clean
            )

        for start in range(0, len(queries), chunk_size):
            chunk = list(queries[start : start + chunk_size])
            body: dict[str, Any] = {
                "queries": chunk,
                "schema": self._schema_version,
                "top": self._max_results,
            }
            if use_semantic is not None:
                body["semantic"] = use_semantic

            try:
                response = await self._post_suggest(body)
            except httpx.TransportError as exc:
                self._unavailable_until = time.monotonic() + self._cooldown
                return failure(
                    f"hed-lsp daemon at {self._base_url} unreachable: {exc!r}; "
                    f"skipping calls for {self._cooldown:g} s"
                )
            except httpx.HTTPError as exc:
                return failure(f"hed-lsp daemon at {self._base_url} request failed: {exc!r}")

            if response.status_code != 200:
                return failure(
                    f"hed-lsp daemon at {self._base_url} answered {response.status_code}"
                    f" ({_error_code(response)})"
                )

            try:
                payload = response.json()
            except ValueError:
                return failure(
                    f"hed-lsp daemon at {self._base_url} returned a body that is not JSON"
                )

            results = payload.get("results") if isinstance(payload, dict) else None
            if not isinstance(results, list):
                return failure(
                    f"Unexpected /v1/suggest response shape from {self._base_url}: "
                    f"{type(payload).__name__}"
                )

            for item in results:
                if not isinstance(item, dict):
                    continue
                index = item.get("index")
                if not isinstance(index, int) or not 0 <= index < len(chunk):
                    continue
                if "error" in item:
                    logger.debug(
                        "hed-lsp daemon rejected query %r: %s", chunk[index], item["error"]
                    )
                    continue
                tags = [
                    entry["tag"]
                    for entry in item.get("suggestions") or []
                    if isinstance(entry, dict)
                    and isinstance(entry.get("tag"), str)
                    and entry["tag"]
                ]
                raw_clean[chunk[index]] = tags
                for tag in tags:
                    if tag not in seen:
                        seen.add(tag)
                        suggestions.append(HedSuggestion(tag=tag))

        return HedSuggestResult(success=True, suggestions=suggestions, raw=raw_clean)

    async def shutdown(self) -> None:
        """Close the HTTP connection pool."""
        if self._http is not None:
            try:
                await self._http.aclose()
            except RuntimeError as exc:
                # The pool was created on a loop that has since closed.
                logger.debug("hed-lsp HTTP client close error: %s", exc)
            self._http = None
            self._http_loop = None


def _check_url(url: str) -> str | None:
    """Why `url` cannot be used as the daemon URL, or None when it can."""
    try:
        parsed = httpx.URL(url)
    except httpx.InvalidURL as exc:
        return f"HED_LSP_URL {url!r} is not a valid URL ({exc}); tag suggestions are off"
    if parsed.scheme not in ("http", "https") or not parsed.host:
        return (
            f"HED_LSP_URL {url!r} must be an http or https URL with a host; tag suggestions are off"
        )
    return None


def _error_code(response: httpx.Response) -> str:
    """The daemon's error code from an error body, or the reason phrase."""
    try:
        payload = response.json()
    except ValueError:
        return response.reason_phrase or "no error body"
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict) and isinstance(error.get("code"), str):
            return error["code"]
    return response.reason_phrase or "no error code"
