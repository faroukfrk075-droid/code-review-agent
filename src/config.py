"""Centralized LLM configuration and factory.

This module is the single place that knows how to construct the review
system's LLM. It is provider-agnostic by design: the current provider is
DeepSeek (LangChain ChatOpenAI with DeepSeek's base URL), but changing
providers/models is a matter of environment variables.

Environment variables (see .env.example):
  DEEPSEEK_API_KEY   (required for get_llm(); never hardcoded)
  DEEPSEEK_MODEL     (default: deepseek-chat)
  DEEPSEEK_BASE_URL  (default: https://api.deepseek.com)
  LLM_TEMPERATURE    (default: 0.1)
  LLM_MAX_TOKENS     (optional; default unset)
  LLM_TIMEOUT        (default: 60 seconds)
  LLM_MAX_RETRIES    (default: 2)

Importing this module never requires an API key and never performs network
I/O. Only get_llm() raises a clear ValueError when the key is missing.
"""

from __future__ import annotations

import os
from typing import Any, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field


def _load_env() -> None:
    """Load environment variables from .env if present (safe on import).

    override=False so real environment variables take precedence, and no-op
    if no .env exists. Import never fails.
    """
    load_dotenv(override=False)


_load_env()

# --- Provider selection -----------------------------------------------------
# Currently DeepSeek via ChatOpenAI. Keep the provider identifier separate so
# a future provider swap is a one-line change plus its own base URL.
PROVIDER = os.getenv("LLM_PROVIDER", "deepseek").lower()

DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"
DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"

# LangSmith / tracing configuration (optional, not required)
LANGCHAIN_TRACING_V2 = os.getenv("LANGCHAIN_TRACING_V2", "false")
LANGCHAIN_PROJECT = os.getenv("LANGCHAIN_PROJECT", "code-review-agent")


class LLMConfig(BaseModel):
    """Unified configuration for the review LLM.

    Fields are environment-driven with safe defaults. `provider` selects the
    LangChain integration; `base_url` points at the provider's API.
    """

    provider: str = Field(
        default="deepseek",
        description="LLM provider identifier (currently 'deepseek').",
    )
    api_key_env: str = Field(
        default="DEEPSEEK_API_KEY",
        description="Name of the environment variable holding the API key.",
    )
    api_key: str | None = Field(
        default=None, description="API key; normally loaded from api_key_env."
    )
    model: str = Field(
        default=DEFAULT_DEEPSEEK_MODEL, description="Model identifier."
    )
    base_url: str | None = Field(
        default=DEFAULT_DEEPSEEK_BASE_URL,
        description="API base URL for the provider.",
    )
    temperature: float = Field(
        default=0.1, description="Sampling temperature (low for deterministic reviews)."
    )
    max_tokens: int | None = Field(
        default=None, description="Max output tokens, if the provider supports it."
    )
    timeout: float = Field(
        default=60.0, description="Request timeout in seconds."
    )
    max_retries: int = Field(
        default=2, description="Retry count for transient API failures."
    )

    def model_dump_for_llm(self) -> dict[str, Any]:
        """Return kwargs suitable for ChatOpenAI construction.

        The API key is passed as `api_key`; base_url only when set.
        """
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
        ValueError: if the provider is unknown or its API key is not set.
    """
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError(
            "DEEPSEEK_API_KEY environment variable is not set. "
            "Create a .env file based on .env.example and set DEEPSEEK_API_KEY "
            "(format: sk-...). See README.md for setup instructions."
        )

    return LLMConfig(
        provider=PROVIDER,
        api_key=api_key,
        model=os.getenv("DEEPSEEK_MODEL", DEFAULT_DEEPSEEK_MODEL),
        base_url=os.getenv("DEEPSEEK_BASE_URL", DEFAULT_DEEPSEEK_BASE_URL),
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
    """Construct a LangChain chat model for the configured provider.

    Requires the API key (raises ValueError if missing, never bare KeyError).
    The ChatOpenAI import is lazy so importing this module never requires
    langchain-openai and never reaches the network.

    Returns:
        A configured chat model instance (ChatOpenAI for DeepSeek).

    Raises:
        ValueError: if the API key is missing or the provider is unsupported.
    """
    cfg = config or get_llm_config()

    if cfg.provider != "deepseek":
        raise ValueError(
            f"Unsupported LLM provider: {cfg.provider!r}. "
            "Currently only 'deepseek' is implemented."
        )

    from langchain_openai import ChatOpenAI  # lazy import

    return ChatOpenAI(**cfg.model_dump_for_llm())


def get_llm(config: LLMConfig | None = None):
    """Alias for build_llm, preserving the original helper name.

    Raises:
        ValueError: if DEEPSEEK_API_KEY is not set.
    """
    return build_llm(config)
