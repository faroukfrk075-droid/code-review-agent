"""Centralized LLM configuration and factory.

This module is the single place that knows how to construct the review
system's LLM using OpenRouter via LangChain ChatOpenAI.

Environment variables (see .env.example):
  OPENROUTER_API_KEY   (required for get_llm() / get_llm_config())
  LLM_BASE_URL         (default: https://openrouter.ai/api/v1)
  LLM_MODEL            (default: openrouter/free)
  LLM_TEMPERATURE      (default: 0.1)
  LLM_MAX_TOKENS       (optional; default unset)
  LLM_TIMEOUT          (default: 60 seconds)
  LLM_MAX_RETRIES      (default: 2)

Importing this module never requires an API key and never performs network
I/O. Only get_llm() / get_llm_config() raise ValueError when the key is missing.
"""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field


def _load_env() -> None:
    """Load environment variables from .env if present (safe on import)."""
    load_dotenv(override=False)


_load_env()

DEFAULT_OPENROUTER_MODEL = "openrouter/free"
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# LangSmith / tracing configuration (optional, not required)
LANGCHAIN_TRACING_V2 = os.getenv("LANGCHAIN_TRACING_V2", "false")
LANGCHAIN_PROJECT = os.getenv("LANGCHAIN_PROJECT", "code-review-agent")


class LLMConfig(BaseModel):
    """Unified configuration for the OpenRouter review LLM."""

    provider: str = Field(
        default="openrouter",
        description="LLM provider identifier.",
    )
    api_key_env: str = Field(
        default="OPENROUTER_API_KEY",
        description="Name of the environment variable holding the API key.",
    )
    api_key: str | None = Field(
        default=None, description="API key; normally loaded from api_key_env."
    )
    model: str = Field(
        default=DEFAULT_OPENROUTER_MODEL, description="OpenRouter model identifier."
    )
    base_url: str | None = Field(
        default=DEFAULT_OPENROUTER_BASE_URL,
        description="OpenRouter API base URL.",
    )
    temperature: float = Field(
        default=0.1, description="Sampling temperature (low for deterministic reviews)."
    )
    max_tokens: int | None = Field(
        default=None, description="Max output tokens, if the model supports it."
    )
    timeout: float = Field(
        default=60.0, description="Request timeout in seconds."
    )
    max_retries: int = Field(
        default=2, description="Retry count for transient API failures."
    )

    def model_dump_for_llm(self) -> dict[str, Any]:
        """Return kwargs suitable for ChatOpenAI construction."""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "timeout": self.timeout,
            "max_retries": self.max_retries,
        }
        if self.api_key is not None:
            kwargs["api_key"] = self.api_key
        if self.base_url:
            kwargs["base_url"] = self.base_url
        if self.max_tokens is not None:
            kwargs["max_tokens"] = self.max_tokens
        return kwargs


def get_llm_config() -> LLMConfig:
    """Build an LLMConfig from environment variables.

    Raises:
        ValueError: if OPENROUTER_API_KEY is not set.
    """
    _load_env()
    api_key = (os.getenv("OPENROUTER_API_KEY") or "").strip()
    if not api_key:
        raise ValueError(
            "OPENROUTER_API_KEY environment variable is not set. "
            "Update .env based on .env.example and set OPENROUTER_API_KEY."
        )
    if api_key.lower() in {
        "your_openrouter_key_here",
        "colle_ta_cle_ici",
        "your_api_key_here",
    }:
        raise ValueError(
            "OPENROUTER_API_KEY is still set to a placeholder. "
            "Replace it in .env with a valid OpenRouter API key."
        )

    model = (os.getenv("LLM_MODEL") or DEFAULT_OPENROUTER_MODEL).strip()
    base_url = (os.getenv("LLM_BASE_URL") or DEFAULT_OPENROUTER_BASE_URL).strip()

    return LLMConfig(
        provider="openrouter",
        api_key_env="OPENROUTER_API_KEY",
        api_key=api_key,
        model=model,
        base_url=base_url,
        temperature=float(os.getenv("LLM_TEMPERATURE", "0.1")),
        max_tokens=_optional_int(os.getenv("LLM_MAX_TOKENS")),
        timeout=float(os.getenv("LLM_TIMEOUT", "60")),
        max_retries=int(os.getenv("LLM_MAX_RETRIES", "2")),
    )


def _optional_int(value: str | None) -> int | None:
    if value is None or value.strip() == "":
        return None
    try:
        return int(value)
    except ValueError:
        return None


def build_llm(config: LLMConfig | None = None):
    """Construct a LangChain ChatOpenAI client configured for OpenRouter."""
    cfg = config or get_llm_config()

    from langchain_openai import ChatOpenAI  # lazy import

    return ChatOpenAI(**cfg.model_dump_for_llm())


def get_llm(config: LLMConfig | None = None):
    """Alias for build_llm, preserving the original helper name."""
    return build_llm(config)