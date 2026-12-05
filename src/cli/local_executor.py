"""Local execution backend for HEDit CLI (standalone mode).

Runs the LangGraph workflow locally without requiring the HEDit backend.
This mode requires additional dependencies: pip install hedit[standalone]

Dependencies: langgraph, langchain, langchain-anthropic, hedtools, etc.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.cli.executor import ExecutionBackend, ExecutionError
from src.utils.llm_usage import summarize, usage_scope
from src.version import __version__

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from src.agents.vision_agent import VisionAgent
    from src.agents.workflow import HedAnnotationWorkflow
    from src.lsp import TagSuggester

# Flag to track if standalone dependencies are available
_STANDALONE_AVAILABLE: bool | None = None


def _check_standalone_deps() -> bool:
    """Check if standalone mode dependencies are installed."""
    global _STANDALONE_AVAILABLE
    if _STANDALONE_AVAILABLE is not None:
        return _STANDALONE_AVAILABLE

    try:
        import langchain  # noqa: F401
        import langchain_anthropic  # noqa: F401
        import langgraph  # noqa: F401

        # hedtools is optional for now (uses GitHub schema fetch)
        _STANDALONE_AVAILABLE = True
    except ImportError:
        _STANDALONE_AVAILABLE = False

    return _STANDALONE_AVAILABLE


class LocalExecutionBackend(ExecutionBackend):
    """Execution backend that runs the LangGraph workflow locally.

    This backend directly executes the multi-agent annotation workflow
    on the local machine. It requires the standalone dependencies to be
    installed via `pip install hedit[standalone]`.

    Benefits:
    - No dependency on external HEDit infrastructure
    - Better privacy (all processing local except LLM calls)
    - Faster response times (no extra network hop to backend)
    - Works offline except for Claude LLM calls

    Requirements:
    - Anthropic credentials (ANTHROPIC_API_KEY env, or a BYOK key)
    - Standalone dependencies installed
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        eval_model: str | None = None,
        vision_model: str | None = None,
        temperature: float = 0.1,
        schema_dir: Path | str | None = None,
    ):
        """Initialize local execution backend.

        Args:
            api_key: BYOK Anthropic API key (None = use ANTHROPIC_API_KEY /
                Claude Platform on AWS credentials from the environment)
            model: Model for text annotation (default: claude-haiku-4-5)
            eval_model: Model for evaluation/assessment agents (default: claude-haiku-4-5)
            vision_model: Model for image annotation (default: claude-haiku-4-5)
            temperature: LLM temperature (0.0-1.0)
            schema_dir: Optional directory with JSON schemas (None = fetch from GitHub)
        """
        # Import defaults from config
        from src.cli.config import (
            DEFAULT_EVAL_MODEL,
            DEFAULT_MODEL,
            DEFAULT_VISION_MODEL,
        )

        # API key is optional at init time - only required for LLM operations
        self._api_key = api_key
        self._model = model or DEFAULT_MODEL
        self._eval_model = eval_model or DEFAULT_EVAL_MODEL
        self._vision_model = vision_model or DEFAULT_VISION_MODEL
        self._temperature = temperature
        self._schema_dir = Path(schema_dir) if schema_dir else None

        # Lazy initialization of workflow and vision agent
        self._workflow: HedAnnotationWorkflow | None = None
        self._vision_agent: VisionAgent | None = None

        # Suggestion client resolution is async, so it happens on first use.
        # After resolution it is a HedLspClient on the local `hedit lsp`
        # daemon's socket when that daemon runs, otherwise a HedEngineClient
        # for the hed-lsp HTTP daemon, or None when HEDIT_LSP=0.
        self._lsp_client: TagSuggester | None = None
        self._lsp_resolved = False
        # True for the HTTP client, which this executor created and closes
        # at the end of each command (it reopens on the next one).
        self._owns_lsp_client = False

    @property
    def mode(self) -> str:
        """Get execution mode name."""
        return "standalone"

    def is_available(self) -> bool:
        """Check if standalone dependencies are installed."""
        return _check_standalone_deps()

    def _ensure_deps(self) -> None:
        """Ensure standalone dependencies are available."""
        if not self.is_available():
            raise ExecutionError(
                "Standalone mode requires additional dependencies",
                code="missing_dependencies",
                detail="Install with: pip install hedit[standalone]",
            )

    def _ensure_api_key(self) -> None:
        """Ensure Anthropic credentials are available for LLM operations."""
        if not self._api_key and not os.environ.get("ANTHROPIC_API_KEY"):
            raise ExecutionError(
                "Anthropic credentials required for standalone mode",
                code="missing_api_key",
                detail="Provide --api-key (sk-ant-...), run 'hedit init', "
                "or set ANTHROPIC_API_KEY in the environment",
            )

    def _get_workflow(self) -> HedAnnotationWorkflow:
        """Get or create the annotation workflow."""
        if self._workflow is None:
            self._ensure_deps()
            self._ensure_api_key()

            from src.agents.workflow import HedAnnotationWorkflow
            from src.utils.anthropic_llm import annotation_thinking, create_anthropic_llm

            # Annotation thinks; see annotation_thinking() for the measurement
            # behind the budget and HEDIT_ANNOTATION_THINKING_BUDGET to change
            # or disable it.
            annotation_llm = create_anthropic_llm(
                model=self._model,
                api_key=self._api_key,
                temperature=self._temperature,
                thinking=annotation_thinking(self._model),
                role="annotation",
            )

            # Evaluation / assessment / feedback share a model with
            # reasoning disabled -- these are short structured tasks
            # where extended thinking only adds latency. See #150.
            evaluation_llm = create_anthropic_llm(
                model=self._eval_model or self._model,
                api_key=self._api_key,
                temperature=self._temperature,
                disable_reasoning=True,
                role="evaluation",
            )

            # Lightweight keyword-extraction model (#148): annotation
            # model with reasoning off and a small token cap.
            keyword_llm = create_anthropic_llm(
                model=self._model,
                api_key=self._api_key,
                temperature=self._temperature,
                max_tokens=200,
                disable_reasoning=True,
                role="keyword",
            )

            self._workflow = HedAnnotationWorkflow(
                llm=annotation_llm,
                evaluation_llm=evaluation_llm,
                assessment_llm=evaluation_llm,
                feedback_llm=evaluation_llm,
                keyword_llm=keyword_llm,
                schema_dir=self._schema_dir,
                use_js_validator=False,  # Use Python validator in standalone
                lsp_client=self._lsp_client,
            )

        return self._workflow

    async def _ensure_lsp_client(self) -> None:
        """Decide which tag-suggestion client this command uses.

        If the opt-in local daemon (`hedit lsp start`) is running, connect
        to its Unix socket. Otherwise use the hed-lsp HTTP daemon at
        `HED_LSP_URL` (default: the public instance). When that daemon
        cannot be reached, suggestions are skipped with one warning.
        Setting HEDIT_LSP=0 disables suggestions entirely.
        """
        if self._lsp_resolved:
            return
        self._lsp_resolved = True

        if os.environ.get("HEDIT_LSP", "").lower() in ("0", "false", "no"):
            return

        from src.lsp import HedEngineClient, HedLspClient
        from src.lsp.daemon import socket_file_path

        socket = socket_file_path()
        if socket.exists():
            try:
                self._lsp_client = await HedLspClient.connect_unix(socket)
                return
            except (ConnectionRefusedError, FileNotFoundError, OSError, TimeoutError) as exc:
                # Stale socket file or daemon refusing connections; fall back
                # to the HTTP daemon. Debug level, since this is a normal
                # degraded path when the daemon was started and then crashed.
                logger.debug(
                    "Could not connect to hedit-lspd at %s (%s); using the hed-lsp HTTP daemon",
                    socket,
                    exc,
                )

        self._lsp_client = HedEngineClient()
        self._owns_lsp_client = True

    async def _close_owned_lsp_client(self) -> None:
        """Close the HTTP client's connections before the command's event loop ends."""
        if self._owns_lsp_client and self._lsp_client is not None:
            await self._lsp_client.shutdown()

    def _get_vision_agent(self) -> VisionAgent:
        """Get or create the vision agent."""
        if self._vision_agent is None:
            self._ensure_deps()
            self._ensure_api_key()

            from src.agents.vision_agent import VisionAgent
            from src.utils.anthropic_llm import create_anthropic_llm

            vision_llm = create_anthropic_llm(
                model=self._vision_model,
                api_key=self._api_key,
                temperature=0.3,  # Slightly higher for vision tasks
                role="vision",
            )

            self._vision_agent = VisionAgent(llm=vision_llm)

        return self._vision_agent

    def _run_async(self, coro: Any) -> Any:
        """Run async coroutine synchronously."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop is not None:
            # Already in async context - use nest_asyncio or create task
            import nest_asyncio

            nest_asyncio.apply()
            return asyncio.get_event_loop().run_until_complete(coro)
        else:
            return asyncio.run(coro)

    @staticmethod
    def _shape_result(
        final_state: dict[str, Any],
        schema_version: str,
        usage: dict[str, Any] | None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Shape a workflow state into a CLI result dictionary.

        The annotation is returned under both names: ``hed_string`` for the
        ExecutionBackend contract, and the API response's field names
        (``annotation``, ``validation_errors``, ``is_faithful``, ...) because
        the text renderer is shared with API mode and reads those.

        Args:
            final_state: Terminal workflow state
            schema_version: HED schema version used
            usage: Token and cache figures for the run, if any were recorded
            extra_metadata: Additional metadata entries to merge

        Returns:
            Result dictionary for the CLI renderers
        """
        annotation = final_state.get("current_annotation", "")
        validation_errors = final_state.get("validation_errors", [])

        metadata = {
            "schema_version": schema_version,
            "validation_attempts": final_state.get("validation_attempts", 0),
            "total_iterations": final_state.get("total_iterations", 0),
            "is_faithful": final_state.get("is_faithful"),
            "is_complete": final_state.get("is_complete"),
            "evaluation_feedback": final_state.get("evaluation_feedback"),
            "assessment_feedback": final_state.get("assessment_feedback"),
            "mode": "standalone",
        }
        if extra_metadata:
            metadata.update(extra_metadata)

        return {
            "status": "success" if final_state.get("is_valid") else "error",
            "hed_string": annotation,
            "annotation": annotation,
            "is_valid": final_state.get("is_valid", False),
            "is_faithful": final_state.get("is_faithful", False),
            "is_complete": final_state.get("is_complete", False),
            "validation_attempts": final_state.get("validation_attempts", 0),
            "validation_messages": validation_errors,
            "validation_errors": validation_errors,
            "validation_warnings": final_state.get("validation_warnings", []),
            "evaluation_feedback": final_state.get("evaluation_feedback", "") or "",
            "assessment_feedback": final_state.get("assessment_feedback", "") or "",
            "usage": usage,
            "metadata": metadata,
        }

    def annotate(
        self,
        description: str,
        schema_version: str = "8.4.0",
        max_validation_attempts: int = 5,
        run_assessment: bool = False,
        no_extend: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Generate HED annotation locally."""
        self._ensure_deps()

        async def _run() -> Any:
            await self._ensure_lsp_client()
            try:
                workflow = self._get_workflow()
                return await workflow.run(
                    input_description=description,
                    schema_version=schema_version,
                    max_validation_attempts=max_validation_attempts,
                    run_assessment=run_assessment,
                    no_extend=no_extend,
                )
            finally:
                await self._close_owned_lsp_client()

        try:
            with usage_scope() as ledger:
                final_state = self._run_async(_run())
        except Exception as e:
            raise ExecutionError(
                f"Annotation failed: {e}",
                code="workflow_error",
                detail=str(e),
            ) from e

        return self._shape_result(final_state, schema_version, summarize(ledger))

    def annotate_image(
        self,
        image_path: Path | str,
        prompt: str | None = None,
        schema_version: str = "8.4.0",
        max_validation_attempts: int = 5,
        run_assessment: bool = False,
        no_extend: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Generate HED annotation from image locally."""
        self._ensure_deps()

        image_path = Path(image_path)
        if not image_path.exists():
            raise ExecutionError(
                f"Image file not found: {image_path}",
                code="file_not_found",
            )

        # Read and encode image
        suffix = image_path.suffix.lower()
        mime_types = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".gif": "image/gif",
            ".webp": "image/webp",
        }
        mime_type = mime_types.get(suffix, "image/png")

        with open(image_path, "rb") as f:
            image_data = base64.b64encode(f.read()).decode("utf-8")
        image_uri = f"data:{mime_type};base64,{image_data}"

        async def _run() -> tuple[str, dict[str, Any], Any]:
            await self._ensure_lsp_client()
            vision_agent = self._get_vision_agent()
            try:
                workflow = self._get_workflow()

                # Step 1: Generate image description
                vision_result = await vision_agent.describe_image(
                    image_data=image_uri,
                    custom_prompt=prompt,
                )
                description = vision_result["description"]

                # Step 2: Generate HED annotation from description
                final_state = await workflow.run(
                    input_description=description,
                    schema_version=schema_version,
                    max_validation_attempts=max_validation_attempts,
                    run_assessment=run_assessment,
                    no_extend=no_extend,
                )
            finally:
                await self._close_owned_lsp_client()

            return description, vision_result, final_state

        try:
            # The vision call and the annotation workflow share one scope, so
            # the reported figures cover the whole image request.
            with usage_scope() as ledger:
                description, vision_result, final_state = self._run_async(_run())
        except Exception as e:
            raise ExecutionError(
                f"Image annotation failed: {e}",
                code="workflow_error",
                detail=str(e),
            ) from e

        result = self._shape_result(
            final_state,
            schema_version,
            summarize(ledger),
            extra_metadata={
                "vision_prompt": vision_result.get("prompt_used"),
                "image_metadata": vision_result.get("metadata"),
            },
        )
        result["description"] = description
        result["image_description"] = description
        result["image_metadata"] = vision_result.get("metadata", {})
        return result

    def validate(
        self,
        hed_string: str,
        schema_version: str = "8.4.0",
    ) -> dict[str, Any]:
        """Validate HED string locally.

        Uses JavaScript validator if available (Node.js + hed-javascript),
        otherwise falls back to Python validator (hedtools).
        """
        self._ensure_deps()

        try:
            from src.validation.hed_validator import (
                get_validator,
                is_js_validator_available,
            )

            # Get validator (prefers JS if available, falls back to Python)
            validator = get_validator(
                schema_version=schema_version,
                prefer_js=True,
                require_js=False,  # Allow fallback to Python
            )
            result = validator.validate(hed_string)

            # Convert ValidationResult to dict format
            messages = []
            for error in result.errors:
                messages.append(f"[ERROR] {error.message}")
            for warning in result.warnings:
                messages.append(f"[WARNING] {warning.message}")

            # Note which validator was used
            validator_type = "javascript" if is_js_validator_available() else "python"

            return {
                "is_valid": result.is_valid,
                "messages": messages,
                "validator": validator_type,
            }
        except ImportError:
            # hedtools not installed, return a warning
            return {
                "is_valid": None,
                "messages": [
                    "Local validation requires hedtools. Install with: pip install hedtools"
                ],
                "validator": None,
            }
        except Exception as e:
            raise ExecutionError(
                f"Validation failed: {e}",
                code="validation_error",
                detail=str(e),
            ) from e

    def health(self) -> dict[str, Any]:
        """Check local backend health."""
        deps_available = self.is_available()

        # Check hedtools availability
        hedtools_available = False
        try:
            import hed  # noqa: F401

            hedtools_available = True
        except ImportError:
            pass

        # Check JS validator availability
        js_validator_available = False
        try:
            from src.validation.hed_validator import is_js_validator_available

            js_validator_available = is_js_validator_available()
        except ImportError:
            pass

        # Determine which validator will be used
        if js_validator_available:
            validator_type = "javascript"
        elif hedtools_available:
            validator_type = "python"
        else:
            validator_type = None

        return {
            "status": "healthy" if deps_available else "unhealthy",
            "version": __version__,
            "mode": "standalone",
            "llm_available": deps_available,
            "validator_available": hedtools_available or js_validator_available,
            "validator_type": validator_type,
            "dependencies": {
                "langgraph": deps_available,
                "langchain": deps_available,
                "hedtools": hedtools_available,
                "hed_javascript": js_validator_available,
            },
        }
