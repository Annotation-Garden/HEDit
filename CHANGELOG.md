# Changelog

Notable changes to HEDit.
Versions follow [PEP 440](https://peps.python.org/pep-0440/) with a prerelease label per branch
(`.dev` on develop, `a` on main; see [docs/development/versioning.md](docs/development/versioning.md)).

This file starts at 0.7.11.
Earlier releases are described in the [GitHub releases](https://github.com/Annotation-Garden/HEDit/releases),
which are generated from the commit log.

## [Unreleased]

## [0.7.11a5] - 2026-12-07

Tag suggestions move to the shared hed-lsp daemon.

### Changed

- **Tag suggestions come from the hed-lsp HTTP daemon (#199)**: the API server and the CLI
  send `POST {HED_LSP_URL}/v1/suggest` (default `https://hedtools.org/hed-lsp`; on hedtools
  `http://hed-lsp:38530` over the Docker network `hed-lsp`, which the deploy scripts join).
  The server no longer spawns a Node hed-lsp child and ignores `HED_LSP_SERVER_JS`; the
  image no longer builds hed-lsp (Node stays for the JavaScript validator), which cuts the
  deploy image from 3.29 GB to 1.96 GB. When the daemon cannot be reached, annotation runs
  without suggestions and logs one warning per process.
  **Privacy note for CLI users**: unless a local `hedit lsp start` daemon is running, the CLI
  now sends the keywords it extracts and the tags it could not validate to the public daemon
  at hedtools.org (which logs no request text). Set `HEDIT_LSP=0` to turn suggestions off,
  or point `HED_LSP_URL` at your own daemon. (#200)
- The edge Workers' KV bindings (`HED_CACHE`, `RATE_LIMITER`) point at the namespaces in the
  sccn Cloudflare account. (#197)
- Deploys check, once the container is healthy, that it reaches the daemon at
  `HED_LSP_URL`, and log an ERROR when it does not. Docker image builds for one branch run
  one at a time, so the version bump's image, not the merge commit's, ends up as `:latest`.

## [0.7.11a4] - 2026-10-27

### Changed

- The edge Worker rejects Turnstile-protected requests when `TURNSTILE_SECRET_KEY` is
  missing, except in development. (#181, #192)
- Both Workers deploy from Actions (`deploy-workers.yml`), which first checks that the edge
  Worker has `BACKEND_API_KEY` and `TURNSTILE_SECRET_KEY` in the target account.
  (#194, #196)
- The backend's CORS list drops the account-scoped `pages.dev` entries, and
  `hedit.pages.dev` visitors are redirected to `annotation.garden/hedit/`. (#191)

## [0.7.11a3] - 2026-10-27

### Fixed

- `/health` now runs a real validation ("Red") through the workflow's active
  validator backend instead of only checking that the schema loader exists,
  so a broken JavaScript validator (Node missing, hed-javascript not built)
  reports `validator_available: false` and a degraded status. The probe
  result is cached for five minutes. (#27)

### Changed

- HEDit is served from annotation.garden paths instead of pages.dev and workers.dev. (#182)
- The server `.env` is rendered from Infisical before each deploy. (#184)
- The Docker base image moves from Debian 11 to Debian 12; image builds had failed since
  2026-09-07. (#186)

## [0.7.11a2] - 2026-09-01

### Fixed

- Frontend: showing an error no longer destroys the results section.
  `displayError` used to replace the entire `#results` markup,
  so after any failed request every later successful annotation threw
  `TypeError: null is not an object` in `displayResults`
  and surfaced as "Failed to display results" until a full page reload.
  Errors now render in a dedicated `#errorBox` container
  and results live in `#resultContent`;
  a CSS rule hides the content whenever the error box is non-empty,
  so the two can never disagree.
- Frontend: error messages, validation errors and warnings, evaluation and
  assessment feedback, and the image description are now escaped or built with
  `textContent` before display, so angle-bracketed validator or model text
  renders as text instead of being parsed as HTML.
- Frontend: a stale "Generated Image Description" box from a previous image
  run is removed when a new result renders, and the box is no longer created
  when the description is empty.

### Changed

- CI actions moved to their current majors: `actions/checkout` v7, `codecov/codecov-action`
  v7, `actions/dependency-review-action` v5, `docker/login-action` v4,
  `docker/metadata-action` v6. The fork-PR review lane stays on `checkout` v6, the last
  version that permits checking out a fork PR head under `pull_request_target`. Dependabot
  now opens its PRs against develop rather than main. (#131, #133, #143, #152, #153)

## [0.7.11] - 2026-08-20

The LLM provider migration, plus token and cache accounting on every surface, and extended
thinking on the annotation agent.

### Added

- **Token, cost, and prompt-cache accounting** per request and per agent role
  (`src/utils/llm_usage.py`), reported on five surfaces: a usage section under every CLI
  annotation, a `usage` object on `/annotate` and `/annotate-from-image` responses (in the
  `result` event for the streaming endpoints), a "Usage and Cache Savings" panel in the web
  app, `llm_calls` / `cache_read_tokens` / `cache_write_tokens` / `cache_hit_rate` /
  `cost_usd` / `uncached_cost_usd` in telemetry events, and a new `GET /metrics` endpoint
  with server-wide totals broken down by role and model. Cost figures use Anthropic list
  prices; a model absent from the price table is counted as an `unpriced_calls` call rather
  than silently dropped. Bring-your-own-key callers get their own numbers in the annotation
  response and 403 from `/metrics`. (#155, #157, #164)
- **`HEDIT_PROMPT_CACHE_TTL`** to select a 5-minute (default) or 1-hour prompt cache
  lifetime. A 1-hour entry costs 2x to write instead of 1.25x and pays off from the third
  request in the hour, which suits interactive single-user traffic; `5m` suits a busy
  server. (#164)
- **Extended thinking on the annotation agent**: a 2048-token budget on Haiku 4.5, adaptive
  on Sonnet 5 (which rejects `enabled`), tunable or disableable with
  `HEDIT_ANNOTATION_THINKING_BUDGET`. Measured over 15 benchmark descriptions, this takes
  first-attempt validity from 5/15 to 13/15, cuts average validation attempts from 1.87 to
  1.13 and total LLM calls by a third, for 24% more cost per request and roughly twice the
  latency. Support roles (evaluation, assessment, feedback, keyword extraction) keep
  reasoning off, and any non-Anthropic model added later defaults to off. (#154, #165)
- **`X-Anthropic-*` request headers**: `X-Anthropic-Key`, `-Model`, `-Eval-Model`,
  `-Vision-Model`, and `-Temperature`. The legacy `X-OpenRouter-*` spellings are still
  accepted by the API and forwarded by the Cloudflare worker, so older clients and cached
  frontends keep working. (#164)
- **Documentation and reproducibility**: [docs/prompt-caching.md](docs/prompt-caching.md)
  (what caches, what it saves, how to verify it), [docs/reasoning.md](docs/reasoning.md)
  (the thinking measurement and per-role policy), `examples/thinking_experiment.py` (the
  harness, to re-run when the default model changes), and integration tests that verify a
  cache write and read against the live endpoint.

### Changed

- **All LLM calls now go to the Claude Platform on AWS** (the Anthropic-operated Messages
  API billed through AWS Marketplace, not Bedrock). Offered models are `claude-haiku-4-5`
  (default for annotation, evaluation, and vision) and `claude-sonnet-5`; Opus is
  deliberately not offered, and the evaluation judge stays on Haiku regardless of the
  annotation model. Legacy OpenRouter-style identifiers such as
  `anthropic/claude-haiku-4.5` are accepted as aliases. Multi-provider support is tracked
  in #163. (#155, #156, #158, #162)
- **Sonnet 5 is presented as the larger, 2.3x-cost option rather than the highest-quality
  one**, in the web app, CLI help, `ALLOWED_MODELS`, `.env.example`, and the deployment
  docs. It stays selectable everywhere it was: Haiku 4.5 with thinking matched it on the
  benchmark, and keeping both available is what lets anyone check that. (#165)
- Only the annotation prompt is large enough to cache (21.8k tokens against Haiku 4.5's
  4096-token minimum), so the other roles carry `cache_control` markers that are harmless
  no-ops rather than padded prompts. `tests/test_annotation_agent.py::TestCachedPrefixStability`
  now guards the prefix against request-specific content leaking in and silently zeroing
  cache reads. (#164)

### Fixed

- **Validator severity mapping** (#161): `hedtools` reports issue severity as an
  `ErrorSeverity` IntEnum, which was compared against the string `"error"`. The comparison
  was always false, so every error was recorded as a warning, `is_valid` was always True,
  and the refinement loop could never fire on the Python-validator path, which is what CLI
  standalone runs and servers without Node use. The JavaScript validator path was
  unaffected.
- An invalid model is now rejected with 400 before credentials are checked, so a bad model
  name no longer surfaces as a credential error. Missing server credentials are 503,
  distinct from 400. (#162)
- API error responses no longer quote the provider's error text. A rejected request used to
  forward the first 200 characters of the provider exception, which a provider can populate
  with request details and which the web app renders as HTML. Every failure class now
  returns a fixed message; the provider's wording stays in the server log. (#167)

### Removed

- OpenRouter and Ollama configuration, factory modules, Docker services, and documentation.
  (#162)
