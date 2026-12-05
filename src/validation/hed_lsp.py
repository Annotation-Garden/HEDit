"""Legacy import shim for the hed-lsp Python integration.

Historically this module wrapped the `hed-suggest` CLI as a synchronous
subprocess. Tag suggestions now come from the hed-lsp HTTP daemon through
`src.lsp.HedEngineClient` (API server and CLI), or from the opt-in local
`hedit lsp` daemon through `src.lsp.HedLspClient`. This file re-exports
those clients and locates a local hed-lsp server.js for `hedit lsp start`.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from src.lsp import HedEngineClient, HedLspClient, HedSuggestion, HedSuggestResult

__all__ = [
    "HedEngineClient",
    "HedLspClient",
    "HedSuggestion",
    "HedSuggestResult",
    "find_lsp_server_js",
    "is_hed_lsp_available",
]


def _server_js_candidates() -> list[Path]:
    env = os.environ.get("HED_LSP_SERVER_JS")
    if env:
        return [Path(env)]
    return [
        Path.home() / "Documents/git/hed/hed-lsp/server/out/server.js",
        Path.home() / "git/hed/hed-lsp/server/out/server.js",
    ]


def find_lsp_server_js() -> Path | None:
    """Return the first existing `hed-lsp` server.js path, or None."""
    for candidate in _server_js_candidates():
        if candidate.exists():
            return candidate
    return None


def is_hed_lsp_available() -> bool:
    """Whether a `node` interpreter and the hed-lsp server.js are reachable.

    Cheap check used by callers (CLI, tests) that want to decide whether
    to spawn a local `HedLspClient` without actually attempting to spawn one.
    The HTTP daemon used by default (`HedEngineClient`) needs neither.
    """
    return shutil.which("node") is not None and find_lsp_server_js() is not None
