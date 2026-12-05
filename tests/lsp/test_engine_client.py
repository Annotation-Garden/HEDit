"""Tests for HedEngineClient, the HTTP client for the hed-lsp daemon.

The live tests call a daemon at HED_LSP_URL (default the local daemon at
http://127.0.0.1:38530) and are skipped when it does not answer. Start
one from a hed-lsp checkout with `bun run compile && node
server/out/daemon/main.js`. Never point these tests at the public URL.

The respx tests cover only the error, retry, and network-failure paths,
where the goal is the client's behavior under specific HTTP conditions.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time

import httpx
import pytest
import respx

from src.lsp import engine
from src.lsp.engine import HedEngineClient

LOCAL_DAEMON_URL = "http://127.0.0.1:38530"
FIXTURE_URL = "http://hed-lsp.test"
PUBLIC_DAEMON_HOST = "hedtools.org"


@pytest.fixture(scope="session")
def daemon_url() -> str:
    """URL of a running hed-lsp daemon, skipping when none answers."""
    url = os.environ.get("HED_LSP_URL", LOCAL_DAEMON_URL).rstrip("/")
    host = httpx.URL(url).host
    if host == PUBLIC_DAEMON_HOST or host.endswith(f".{PUBLIC_DAEMON_HOST}"):
        pytest.skip(f"HED_LSP_URL {url} is the public daemon; live tests run only locally")
    try:
        status = httpx.get(f"{url}/v1/health", timeout=3.0).status_code
    except httpx.HTTPError as exc:
        status = None
        reason = f"No hed-lsp daemon at {url} ({exc!r}); start one to run live tests"
    else:
        reason = f"hed-lsp daemon at {url} is not ready (HTTP {status})"
    if status != 200:
        pytest.skip(reason)
    return url


@pytest.fixture(autouse=True)
def _reset_failure_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each test starts as a fresh process that has not warned yet."""
    monkeypatch.setattr(engine, "_failure_warned", False)


def _suggest_body(*pairs: tuple[str, list[str]]) -> dict:
    """A /v1/suggest answer in the shape of the daemon contract."""
    return {
        "apiVersion": "1.0",
        "schema": {"requested": "8.4.0", "used": "8.4.0"},
        "results": [
            {"index": i, "query": q, "suggestions": [{"tag": t} for t in tags]}
            for i, (q, tags) in enumerate(pairs)
        ],
    }


def _error_body(code: str) -> dict:
    return {
        "apiVersion": "1.0",
        "error": {"code": code, "message": code.lower()},
        "requestId": "test",
    }


# --- live daemon ---------------------------------------------------------


async def test_live_suggest_button_press(daemon_url: str) -> None:
    client = HedEngineClient(daemon_url)
    try:
        result = await client.suggest("button press")
    finally:
        await client.shutdown()
    assert result.success, result.error
    tags = [s.tag for s in result.suggestions]
    assert "Button" in tags or "Press" in tags
    assert result.raw["button press"] == tags


async def test_live_default_constructor_reads_hed_lsp_url(
    daemon_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HED_LSP_URL", daemon_url)
    client = HedEngineClient()
    try:
        assert client.base_url == daemon_url
        result = await client.suggest("button press")
    finally:
        await client.shutdown()
    assert result.success, result.error
    assert {"Button", "Press"} & {s.tag for s in result.suggestions}


async def test_live_batch_keeps_valid_queries_and_drops_rejected_items(daemon_url: str) -> None:
    client = HedEngineClient(daemon_url)
    try:
        result = await client.suggest("button press", "   ", "red")
    finally:
        await client.shutdown()
    assert result.success, result.error
    # The blank query is an item error in a 200 answer; the others return.
    assert set(result.raw) == {"button press", "red"}
    assert "Red" in result.raw["red"]
    # The flat list holds each tag once.
    tags = [s.tag for s in result.suggestions]
    assert len(tags) == len(set(tags))


async def test_live_batch_over_daemon_limit_is_split(daemon_url: str) -> None:
    queries = [f"red {i}" for i in range(engine.MAX_QUERIES_PER_REQUEST + 5)]
    client = HedEngineClient(daemon_url)
    try:
        result = await client.suggest(*queries)
    finally:
        await client.shutdown()
    assert result.success, result.error
    assert set(result.raw) == set(queries)


async def test_live_unknown_schema_is_a_failure(daemon_url: str) -> None:
    client = HedEngineClient(daemon_url, schema_version="0.0.1")
    try:
        result = await client.suggest("button press")
    finally:
        await client.shutdown()
    assert not result.success
    assert "400" in (result.error or "")
    assert "UNKNOWN_SCHEMA" in (result.error or "")


async def test_no_queries_is_a_failure_without_a_request() -> None:
    client = HedEngineClient(FIXTURE_URL)
    result = await client.suggest()
    assert not result.success
    assert result.error == "No queries provided"


# --- HTTP fixtures: retry and failure paths ------------------------------


@respx.mock
@pytest.mark.parametrize(
    ("status", "code", "retry_after"),
    [(429, "RATE_LIMITED", 1), (503, "SEMANTIC_BUSY", 5)],
)
async def test_short_retry_after_is_waited_out_and_retried_once(
    status: int, code: str, retry_after: int
) -> None:
    route = respx.post(f"{FIXTURE_URL}/v1/suggest").mock(
        side_effect=[
            httpx.Response(
                status, headers={"Retry-After": str(retry_after)}, json=_error_body(code)
            ),
            httpx.Response(200, json=_suggest_body(("button press", ["Button", "Press"]))),
        ]
    )
    client = HedEngineClient(FIXTURE_URL)
    started = time.monotonic()
    try:
        result = await client.suggest("button press")
    finally:
        await client.shutdown()
    assert time.monotonic() - started >= retry_after
    assert route.call_count == 2
    assert result.success
    assert [s.tag for s in result.suggestions] == ["Button", "Press"]


@respx.mock
async def test_429_twice_is_a_failure_after_one_retry() -> None:
    route = respx.post(f"{FIXTURE_URL}/v1/suggest").mock(
        return_value=httpx.Response(
            429, headers={"Retry-After": "1"}, json=_error_body("RATE_LIMITED")
        )
    )
    client = HedEngineClient(FIXTURE_URL)
    try:
        result = await client.suggest("button press")
    finally:
        await client.shutdown()
    assert route.call_count == 2
    assert not result.success
    assert "429" in (result.error or "") and "RATE_LIMITED" in (result.error or "")


@respx.mock
async def test_503_with_long_retry_after_is_not_retried() -> None:
    route = respx.post(f"{FIXTURE_URL}/v1/suggest").mock(
        return_value=httpx.Response(
            503, headers={"Retry-After": "30"}, json=_error_body("SCHEMA_UNAVAILABLE")
        )
    )
    client = HedEngineClient(FIXTURE_URL)
    try:
        result = await client.suggest("button press")
    finally:
        await client.shutdown()
    assert route.call_count == 1
    assert not result.success
    assert "503" in (result.error or "") and "SCHEMA_UNAVAILABLE" in (result.error or "")


@respx.mock
async def test_503_without_retry_after_is_not_retried() -> None:
    route = respx.post(f"{FIXTURE_URL}/v1/suggest").mock(
        return_value=httpx.Response(503, json=_error_body("OVERLOADED"))
    )
    client = HedEngineClient(FIXTURE_URL)
    try:
        result = await client.suggest("button press")
    finally:
        await client.shutdown()
    assert route.call_count == 1
    assert not result.success


@respx.mock
async def test_connection_error_is_a_failure_result() -> None:
    respx.post(f"{FIXTURE_URL}/v1/suggest").mock(side_effect=httpx.ConnectError("refused"))
    client = HedEngineClient(FIXTURE_URL)
    try:
        result = await client.suggest("button press")
    finally:
        await client.shutdown()
    assert not result.success
    assert result.suggestions == []
    assert "unreachable" in (result.error or "")


@respx.mock
async def test_failures_warn_once_per_process(caplog: pytest.LogCaptureFixture) -> None:
    respx.post(f"{FIXTURE_URL}/v1/suggest").mock(side_effect=httpx.ConnectError("refused"))
    client = HedEngineClient(FIXTURE_URL)
    with caplog.at_level(logging.DEBUG, logger=engine.logger.name):
        try:
            for _ in range(3):
                assert not (await client.suggest("button press")).success
        finally:
            await client.shutdown()
    records = [r for r in caplog.records if r.name == engine.logger.name]
    assert [r.levelno for r in records].count(logging.WARNING) == 1
    assert [r.levelno for r in records].count(logging.DEBUG) == 2


@respx.mock
async def test_body_that_is_not_json_is_a_failure() -> None:
    respx.post(f"{FIXTURE_URL}/v1/suggest").mock(
        return_value=httpx.Response(200, text="<html>proxy error</html>")
    )
    client = HedEngineClient(FIXTURE_URL)
    try:
        result = await client.suggest("button press")
    finally:
        await client.shutdown()
    assert not result.success
    assert "not JSON" in (result.error or "")


def test_client_survives_a_new_event_loop(daemon_url: str) -> None:
    """The CLI runs each command with asyncio.run; the pool is rebuilt per loop."""
    client = HedEngineClient(daemon_url)

    async def one_command() -> list[str]:
        result = await client.suggest("button press")
        assert result.success, result.error
        return [s.tag for s in result.suggestions]

    # No shutdown between the two runs: the second loop must not reuse the
    # first loop's connection pool.
    first = asyncio.run(one_command())
    second = asyncio.run(one_command())
    assert first == second
    asyncio.run(client.shutdown())


async def test_live_validation_agent_gets_suggestions_through_engine(daemon_url: str) -> None:
    """The validation agent, unchanged, reads suggestions from the HTTP client."""
    from src.agents.validation_agent import ValidationAgent
    from src.utils.schema_loader import HedSchemaLoader

    client = HedEngineClient(daemon_url)
    agent = ValidationAgent(HedSchemaLoader(), use_javascript=False, lsp_client=client)
    try:
        suggestions = await agent._get_tag_suggestions(["button press"])
    finally:
        await client.shutdown()
    assert {"Button", "Press"} & set(suggestions["button press"])


async def test_live_semantic_batch_is_split_at_20(daemon_url: str) -> None:
    """25 semantic queries exceed the daemon's MAX_SEMANTIC_QUERIES (20)."""
    queries = [f"button {i}" for i in range(25)]
    client = HedEngineClient(daemon_url)
    try:
        result = await client.suggest(*queries, use_semantic=True)
    finally:
        await client.shutdown()
    assert result.success, result.error
    assert set(result.raw) == set(queries)


@pytest.mark.parametrize("url", ["http://host:abc", "ftp://host", "not a url", "http://"])
async def test_malformed_url_behaves_as_no_client(
    url: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger=engine.logger.name):
        client = HedEngineClient(url)
        result = await client.suggest("button press")
        again = await client.suggest("button press")
    await client.shutdown()
    assert not result.success and not again.success
    assert "HED_LSP_URL" in (result.error or "")
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1


async def test_refused_connection_starts_a_cooldown() -> None:
    """A real refused port: the first call fails, the next is skipped at once."""
    client = HedEngineClient("http://127.0.0.1:1")
    try:
        first = await client.suggest("button press")
        started = time.monotonic()
        second = await client.suggest("button press")
        elapsed = time.monotonic() - started
    finally:
        await client.shutdown()
    assert not first.success and "unreachable" in (first.error or "")
    assert not second.success and "cool-down" in (second.error or "")
    assert elapsed < 0.1


@respx.mock
@pytest.mark.parametrize(
    "error", [httpx.ConnectTimeout("connect timed out"), httpx.ReadTimeout("read timed out")]
)
async def test_timeout_starts_a_cooldown_that_expires(error: httpx.TransportError) -> None:
    route = respx.post(f"{FIXTURE_URL}/v1/suggest").mock(
        side_effect=[error, httpx.Response(200, json=_suggest_body(("red", ["Red"])))]
    )
    client = HedEngineClient(FIXTURE_URL, cooldown=0.5)
    try:
        assert not (await client.suggest("red")).success
        skipped = await client.suggest("red")
        assert route.call_count == 1
        assert "cool-down" in (skipped.error or "")
        await asyncio.sleep(0.6)
        after = await client.suggest("red")
    finally:
        await client.shutdown()
    assert route.call_count == 2
    assert after.success and after.raw == {"red": ["Red"]}


def test_connect_timeout_is_shorter_than_the_call_timeout() -> None:
    client = HedEngineClient(FIXTURE_URL)
    assert client._timeout.connect == engine.DEFAULT_CONNECT_TIMEOUT_SECONDS == 2.0
    assert client._timeout.read == engine.DEFAULT_TIMEOUT_SECONDS == 10.0


@respx.mock
async def test_failure_in_a_later_chunk_keeps_earlier_results() -> None:
    first = [f"q{i}" for i in range(engine.MAX_QUERIES_PER_REQUEST)]
    queries = [*first, "late"]
    route = respx.post(f"{FIXTURE_URL}/v1/suggest").mock(
        side_effect=[
            httpx.Response(200, json=_suggest_body(*[(q, ["Red"]) for q in first])),
            httpx.Response(503, headers={"Retry-After": "30"}, json=_error_body("OVERLOADED")),
        ]
    )
    client = HedEngineClient(FIXTURE_URL)
    try:
        result = await client.suggest(*queries)
    finally:
        await client.shutdown()
    assert route.call_count == 2
    assert not result.success
    assert "503" in (result.error or "")
    assert set(result.raw) == set(first)
    assert [s.tag for s in result.suggestions] == ["Red"]
