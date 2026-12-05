"""Clients for the hed-lsp tag-suggestion engine.

`HedEngineClient` calls the hed-lsp HTTP daemon (`HED_LSP_URL`) and is
the default for the API server and the CLI. `HedLspClient` speaks the
LSP wire protocol (JSON-RPC over Content-Length framing) to a local
server, either a spawned Node child or the opt-in `hedit lsp` daemon's
Unix socket. Both return the same `HedSuggestResult`, and callers type
them as `TagSuggester`.
"""

from src.lsp.client import HedLspClient, HedSuggestion, HedSuggestResult
from src.lsp.engine import HedEngineClient, TagSuggester

__all__ = [
    "HedEngineClient",
    "HedLspClient",
    "HedSuggestion",
    "HedSuggestResult",
    "TagSuggester",
]
