"""Which tag-suggestion client the CLI picks, without mocks.

`LocalExecutionBackend._ensure_lsp_client` prefers the opt-in local daemon
(`hedit lsp start`) when its Unix socket answers, falls back to the hed-lsp
HTTP daemon otherwise, and uses no client when HEDIT_LSP=0. The runtime
directory is pointed at a short temporary directory through
HEDIT_LSP_RUNTIME_DIR, so the user's own daemon is never touched.
"""

from __future__ import annotations

import asyncio
import os
import signal
import socket
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from src.cli.local_executor import LocalExecutionBackend
from src.lsp import HedEngineClient, HedLspClient
from src.lsp.daemon import socket_file_path

LOCAL_DAEMON_URL = "http://127.0.0.1:38530"


@pytest.fixture
def runtime_dir(monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A short runtime dir (macOS caps AF_UNIX paths at 104 bytes)."""
    with tempfile.TemporaryDirectory(prefix="hedit-cli-", dir="/tmp") as path:
        monkeypatch.setenv("HEDIT_LSP_RUNTIME_DIR", path)
        monkeypatch.delenv("HEDIT_LSP", raising=False)
        yield Path(path)


async def test_no_socket_uses_the_http_daemon_and_closes_it_per_command(
    runtime_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = os.environ.get("HED_LSP_URL", LOCAL_DAEMON_URL)
    monkeypatch.setenv("HED_LSP_URL", url)
    backend = LocalExecutionBackend()
    await backend._ensure_lsp_client()

    client = backend._lsp_client
    assert isinstance(client, HedEngineClient)
    assert client.base_url == url.rstrip("/")
    assert backend._owns_lsp_client

    # One command: the pool opens on first use and closes at the end.
    await client._client()
    assert client._http is not None
    await backend._close_owned_lsp_client()
    assert client._http is None


async def test_hedit_lsp_0_gives_no_client(
    runtime_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HEDIT_LSP", "0")
    backend = LocalExecutionBackend()
    await backend._ensure_lsp_client()
    assert backend._lsp_client is None
    assert not backend._owns_lsp_client


async def test_stale_socket_falls_back_to_the_http_daemon(runtime_dir: Path) -> None:
    # A socket file nobody listens on, as left behind by a crashed daemon.
    sock_path = socket_file_path()
    stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    stale.bind(str(sock_path))
    stale.close()
    assert sock_path.exists()

    backend = LocalExecutionBackend()
    await backend._ensure_lsp_client()
    assert isinstance(backend._lsp_client, HedEngineClient)
    assert backend._owns_lsp_client
    await backend._close_owned_lsp_client()


async def test_running_local_daemon_is_preferred(
    hed_lsp_server_js: Path, runtime_dir: Path
) -> None:
    env = {**os.environ, "HED_LSP_SERVER_JS": str(hed_lsp_server_js)}
    daemon = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "src.lsp.daemon",
        "--runtime-dir",
        str(runtime_dir),
        env=env,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    backend = LocalExecutionBackend()
    try:
        sock_path = socket_file_path()
        for _ in range(400):
            if sock_path.exists():
                break
            await asyncio.sleep(0.05)
        else:
            pytest.fail(f"daemon never created {sock_path}")

        await backend._ensure_lsp_client()
        client = backend._lsp_client
        assert isinstance(client, HedLspClient)
        assert not backend._owns_lsp_client
        result = await client.suggest("red square")
        assert result.success, result.error
        assert "Red" in result.raw["red square"]
        await client.shutdown()
    finally:
        if daemon.returncode is None:
            daemon.send_signal(signal.SIGTERM)
            try:
                await asyncio.wait_for(daemon.wait(), timeout=10.0)
            except TimeoutError:
                daemon.kill()
                await daemon.wait()
