"""Deterministic transient-error fallback for LangChain chat models."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def is_transient_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    if isinstance(exc, ValueError):
        return False

    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        response = getattr(exc, "response", None)
        status_code = getattr(response, "status_code", None)
    if status_code is None:
        status_code = getattr(getattr(exc, "response", None), "status", None)
    if status_code is not None:
        try:
            code = int(status_code)
        except (TypeError, ValueError):
            code = None
        if code is not None:
            return code == 429 or 500 <= code < 600

    exc_name = type(exc).__name__.lower()
    return "timeout" in exc_name or "connection" in exc_name


class _FallbackStructured:
    def __init__(self, primary: Any, fallback_factory: Any) -> None:
        self.primary = primary
        self.fallback_factory = fallback_factory

    def invoke(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return self.primary.invoke(messages, *args, **kwargs)
        except Exception as exc:
            if not is_transient_error(exc):
                raise
            fallback = self.fallback_factory()
            if fallback is None:
                raise
            return fallback.invoke(messages, *args, **kwargs)


class FallbackLLM:
    def __init__(
        self,
        primary: Any,
        primary_provider: str,
        primary_model: str,
        fallback: Any,
        fallback_provider: str,
        fallback_model: str,
    ) -> None:
        self.primary = primary
        self.primary_provider = primary_provider
        self.primary_model = primary_model
        self.fallback = fallback
        self.fallback_provider = fallback_provider
        self.fallback_model = fallback_model

    def _record_response(self, response: Any, provider: str, model: str) -> Any:
        logger.info("LLM response served by provider=%s model=%s", provider, model)
        if hasattr(response, "response_metadata"):
            try:
                response.response_metadata = dict(response.response_metadata or {})
                response.response_metadata["llm_provider"] = provider
                response.response_metadata["llm_model"] = model
            except (AttributeError, TypeError):
                pass
        return response

    def invoke(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            response = self.primary.invoke(messages, *args, **kwargs)
            return self._record_response(response, self.primary_provider, self.primary_model)
        except Exception as exc:
            if not is_transient_error(exc):
                raise

        logger.info(
            "LLM transient failure; falling back provider=%s model=%s",
            self.fallback_provider,
            self.fallback_model,
        )
        response = self.fallback.invoke(messages, *args, **kwargs)
        return self._record_response(response, self.fallback_provider, self.fallback_model)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> _FallbackStructured:
        primary_structured = self.primary.with_structured_output(schema, **kwargs)

        def fallback_factory() -> Any | None:
            try:
                return self.fallback.with_structured_output(schema, **kwargs)
            except Exception:
                return None

        wrapper = _FallbackStructured(primary_structured, fallback_factory)

        # Attach provider/model for metadata logging at invoke time.
        def invoke(messages: Any, *args: Any, **kwargs: Any) -> Any:
            try:
                response = primary_structured.invoke(messages, *args, **kwargs)
                logger.info(
                    "LLM response served by provider=%s model=%s",
                    self.primary_provider,
                    self.primary_model,
                )
                return response
            except Exception as exc:
                if not is_transient_error(exc):
                    raise
                logger.info(
                    "LLM transient failure; falling back provider=%s model=%s",
                    self.fallback_provider,
                    self.fallback_model,
                )
                fallback = fallback_factory()
                if fallback is None:
                    raise
                response = fallback.invoke(messages, *args, **kwargs)
                logger.info(
                    "LLM response served by provider=%s model=%s",
                    self.fallback_provider,
                    self.fallback_model,
                )
                return response

        wrapper.invoke = invoke
        return wrapper
