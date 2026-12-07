# HED Language Server Protocol (LSP) Integration

## Overview
hed-lsp suggests valid HED tags for natural language terms, such as "button press" or "visual flash".
HEDit uses it in two places:
the semantic preprocessing node of the workflow (hints from extracted keywords)
and the validation agent (replacements for invalid tags).
Instead of relying solely on the LLM's knowledge of HED tags, which can hallucinate,
the suggestions come from the actual schema.

## How HEDit reaches hed-lsp
- **HTTP daemon (default, API server and CLI):** `src/lsp/engine.py`, `HedEngineClient`.
  It calls `POST {HED_LSP_URL}/v1/suggest`,
  with `HED_LSP_URL` defaulting to the public daemon at `https://hedtools.org/hed-lsp`.
  The timeout is 10 seconds, and a 429 or 503 is retried once when `Retry-After` is at most 5 seconds.
  The contract is hed-lsp `docs/daemon.md`.
- **Local daemon (opt-in, CLI only):** `hedit lsp start` runs `src/lsp/daemon.py`,
  which spawns a local hed-lsp `server.js` (`HED_LSP_SERVER_JS` or `--server-js`)
  and serves it on a Unix socket.
  When that socket exists, the CLI uses it through `HedLspClient.connect_unix` instead of the HTTP daemon.

Both clients return the same `HedSuggestResult`, and callers type them as `TagSuggester`.
When the daemon cannot be reached, suggestions are skipped with one warning per process,
and validation is unaffected.
`HED_LSP_DISABLE=1` (API server) and `HEDIT_LSP=0` (CLI) turn suggestions off.

## Deployment
The HEDit image does not build hed-lsp; it keeps Node only for the hed-javascript validator.
On hedtools the deploy scripts attach the HEDit containers to the `hed-lsp` Docker network when it exists,
so the server sets `HED_LSP_URL=http://hed-lsp:38530`
and HEDit has its own client address for the daemon's rate limit.
Elsewhere HEDit uses the public URL.
Containers join the `hed-lsp` network only at deploy time, so if that network is recreated, redeploy HEDit to attach again.

## Local development
Run a daemon from a hed-lsp checkout and point HEDit at it:

```bash
bun install && bun run compile
node server/out/daemon/main.js   # listens on 127.0.0.1:38530
export HED_LSP_URL=http://127.0.0.1:38530
uv run pytest tests/lsp/test_engine_client.py -v
```

The live tests in `tests/lsp/test_engine_client.py` are skipped when no daemon answers at `HED_LSP_URL`
(default `http://127.0.0.1:38530`).
