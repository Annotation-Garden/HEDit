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

import httpx
import pytest
import respx

from src.lsp import engine
from src.lsp.engine import HedEngineClient

LOCAL_DAEMON_URL = "http://127.0.0.1:38530"
FIXTURE_URL = "http://hed-lsp.test"


@pytest.fixture(scope="session")
def daemon_url() -> str:
    """URL of a running hed-lsp daemon, skipping when none answers."""
    url = os.environ.get("HED_LSP_URL", LOCAL_DAEMON_URL).rstrip("/")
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
async def test_429_with_short_retry_after_is_retried_once() -> None:
    route = respx.post(f"{FIXTURE_URL}/v1/suggest").mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "1"}, json=_error_body("RATE_LIMITED")),
            httpx.Response(200, json=_suggest_body(("button press", ["Button", "Press"]))),
        ]
    )
    client = HedEngineClient(FIXTURE_URL)
    try:
        result = await client.suggest("button press")
    finally:
        await client.shutdown()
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
